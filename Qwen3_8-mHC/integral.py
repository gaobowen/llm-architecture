"""Integral DeltaNet readout (arXiv:2611.32063) on the existing grouped GDN."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .model import GatedDeltaNet, Qwen38Config, Qwen38ForCausalLM, normalized_heads, recurrent_delta


@dataclass(frozen=True)
class IntegralConfig(Qwen38Config):
    integration_rank: int = 128
    integration_tau: float = 1024.0

    def __post_init__(self):
        super().__post_init__()
        if (
            self.integration_rank < 1
            or not math.isfinite(self.integration_tau)
            or self.integration_tau <= 0
        ):
            raise ValueError("Expected a positive rank and finite positive integration time")


class ChannelGate(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.linear_head_dim
        width = cfg.linear_value_heads * self.dim
        self.down = nn.Linear(cfg.hidden_size, cfg.integration_rank, bias=False)
        self.up = nn.Linear(cfg.integration_rank, width, bias=False)
        # Inverse softplus(1/tau). Keep this offset and the gate activation in FP32.
        self.bias = nn.Parameter(
            torch.full((width,), math.log(math.expm1(1 / cfg.integration_tau)))
        )
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return (self.up(self.down(x)).float() + self.bias.float()).unflatten(-1, (-1, self.dim))


def chunk_integral(q, k, v, g, beta, gamma, lam, state, use_cache):
    """Use the official readout kernel with GDN's per-head decay and shared Q/K."""
    try:
        from integral_deltanet.ops import chunk_readout_kda
    except ImportError as exc:
        raise ImportError(
            "Set up the pinned Integral-DeltaNet kernels as described in README.md"
        ) from exc

    length = q.size(1)
    group = v.size(2) // q.size(2)
    q = normalized_heads(q, group).to(v.dtype)
    k = normalized_heads(k, group).to(v.dtype)
    # C16 requires alignment. g=0, beta=0 and lambda=0 leave BOTH carries unchanged.
    pad = -length % 16
    if pad:
        q, k, v, gamma, lam = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v, gamma, lam))
        g, beta = (F.pad(t, (0, 0, 0, pad)) for t in (g, beta))
    out, final = chunk_readout_kda(
        q,
        k,
        v,
        g.unsqueeze(-1).expand_as(k),
        beta,
        gamma,
        lam,
        initial_state=state,
        output_final_state=use_cache,
        chunk_size=16,
        implementation="triton",
        builder="triton",
    )
    return out[:, :length], final


class IntegralReadout(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gamma = ChannelGate(cfg)
        self.lam = ChannelGate(cfg)

    def gates(self, x):
        # exp(-softplus(a)) = sigmoid(-a), 1 - exp(-softplus(b)) = sigmoid(b).
        return torch.sigmoid(-self.gamma(x)), torch.sigmoid(self.lam(x))

    def forward(self, x, q, k, v, g, beta, state, use_cache):
        gamma, lam = self.gates(x)
        if q.is_cuda and q.size(1) > 1 and q.dtype == torch.bfloat16 and q.size(-1) == 128:
            return chunk_integral(q, k, v, g, beta, gamma, lam, state, use_cache)
        return recurrent_delta(q, k, v, g, beta, state, gates=(gamma, lam))


class IntegralForCausalLM(Qwen38ForCausalLM):
    def __init__(self, config):
        # Initialize shared weights in exactly the same RNG order as the GDN baseline.
        super().__init__(config)
        for layer in self.model.layers:
            if isinstance(layer.attn, GatedDeltaNet):
                layer.attn.integration = IntegralReadout(config)
