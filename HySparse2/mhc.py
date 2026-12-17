"""Per-token manifold-constrained hyper-connections for attention and FFN branches."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import HySparse2Config


def sinkhorn(logits: Tensor, iterations: int) -> Tensor:
    """Normalize columns then rows in log space without exponentiating large logits."""
    for _ in range(iterations):
        logits = logits - logits.logsumexp(dim=-2, keepdim=True)
        logits = logits - logits.logsumexp(dim=-1, keepdim=True)
    return logits.exp()


class ResidualState(NamedTuple):
    """The skip path and write gates for one invocation of a sublayer."""

    skip: Tensor
    post: Tensor | None

    def add(self, update: Tensor) -> Tensor:
        update = update.unsqueeze(-2)
        if self.post is not None:
            update = self.post * update
        return self.skip + update


class HyperConnection(nn.Module):
    """Read one [B,T,D] branch input from [B,T,N,D] and prepare its residual update."""

    def __init__(self, cfg: HySparse2Config):
        super().__init__()
        self.n = n = cfg.num_streams
        self.eps = cfg.norm_eps
        self.iterations = cfg.sinkhorn_iterations
        if n == 1:
            return

        # Pack the dynamic maps into a single projection. The identity variant
        # has no residual logits, mixing parameters or Sinkhorn computation.
        full = cfg.residual_mode == "mhc"
        width = 2 * n + (n * n if full else 0)
        self.weight = nn.Parameter(torch.empty(width, n * cfg.hidden_size))
        nn.init.normal_(self.weight, std=0.02)
        self.scale = nn.Parameter(torch.full((3 if full else 2,), 0.01))
        # Start close to a mean read and a unit write on every stream.
        self.pre_bias = nn.Parameter(torch.full((n,), -math.log(n - 1)))
        self.post_bias = nn.Parameter(torch.zeros(n))
        self.res_bias = nn.Parameter(2.0 * torch.eye(n)) if full else None

    def forward(self, x: Tensor) -> tuple[Tensor, ResidualState]:
        n = self.n
        if n == 1:
            return x.squeeze(-2), ResidualState(x, None)

        # Mapping coefficients and small matrix reductions stay in FP32 under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            flat = F.rms_norm(x.flatten(-2).float(), (self.weight.size(1),), eps=self.eps)
            logits = F.linear(flat, self.weight.float())
            pre = (logits[..., :n] * self.scale[0] + self.pre_bias).sigmoid()
            post = 2 * (logits[..., n : 2 * n] * self.scale[1] + self.post_bias).sigmoid()
            branch = (pre.unsqueeze(-2) @ x.float()).squeeze(-2)
            skip = x
            if self.res_bias is not None:
                res = logits[..., 2 * n :].unflatten(-1, (n, n))
                matrix = sinkhorn(res * self.scale[2] + self.res_bias, self.iterations)
                skip = (matrix @ x.float()).to(x.dtype)
        return branch.to(x.dtype), ResidualState(skip, post.unsqueeze(-1).to(x.dtype))
