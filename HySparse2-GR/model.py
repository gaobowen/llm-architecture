"""Qwen4-style gated residuals in the unchanged HySparse2 pre-norm decoder."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from HySparse2 import HySparse2Config, HySparse2ForCausalLM
from HySparse2.mhc import ResidualState
from HySparse2.model import DecoderLayer


@dataclass(frozen=True)
class GRConfig(HySparse2Config):
    _residual_modes = ("gr",)
    residual_mode: Literal["gr"] = "gr"
    # At four streams, 2 * rank + streams = 8 rows, matching mHC-Identity.
    gr_rank: int = 2

    def __post_init__(self):
        super().__post_init__()
        if self.gr_rank < 1:
            raise ValueError("gr_rank must be positive")


class GatedResidual(nn.Module):
    """Channel-wise read, scalar write per stream, identity skip. Read-only at the head."""

    def __init__(self, cfg: GRConfig, *, read_only: bool = False):
        super().__init__()
        self.n, self.eps = cfg.num_streams, cfg.norm_eps
        width = self.n * cfg.hidden_size
        # Like the baseline connection maps, these are AdamW parameters.
        self.down = nn.Parameter(torch.empty(cfg.gr_rank, width))
        self.up = nn.Parameter(torch.empty(width, cfg.gr_rank))
        self.write = None if read_only else nn.Parameter(torch.empty(self.n, width))
        for param in self.parameters():
            nn.init.normal_(param, std=0.02)

    def _gates(self, x: Tensor):
        # Normalize each stream separately. The backbone retains its learned
        # pre-attention, pre-FFN and final RMSNorm after the gated mean.
        with torch.autocast(device_type=x.device.type, enabled=False):
            streams = F.rms_norm(x.float(), (x.size(-1),), eps=self.eps)
            flat = streams.flatten(-2)
            latent = F.silu(F.linear(flat, self.down.float()) / self.n)
            read = F.linear(latent, self.up.float()).sigmoid().view_as(streams)
            branch = (streams * read).mean(-2).to(x.dtype)
            if self.write is None:
                return branch, None
            post = 2 * (F.linear(flat, self.write.float()) / self.n).sigmoid()
            return branch, post.unsqueeze(-1).to(x.dtype)

    def forward(self, x: Tensor):
        # Avoid saving a full [B,T,N,D] read gate at all 47 sites for backward.
        if self.training and torch.is_grad_enabled():
            branch, post = checkpoint(self._gates, x, use_reentrant=False, preserve_rng_state=False)
        else:
            branch, post = self._gates(x)
        if self.write is None:
            return branch
        return branch, ResidualState(x, post)


class GRForCausalLM(HySparse2ForCausalLM):
    def __init__(self, config: GRConfig):
        # Initialize the entire backbone first, preserving the seed-to-weight
        # mapping of the historical four-stream mHC-Identity run.
        super().__init__(config)
        layers = [m for m in self.model.modules() if isinstance(m, DecoderLayer)]
        for layer in layers:
            layer.attn_residual = GatedResidual(config)
            layer.ffn_residual = GatedResidual(config)
        self.model.stream_readout = GatedResidual(config, read_only=True)
