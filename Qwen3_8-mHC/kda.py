"""Kimi Delta Attention for the grouped Qwen3.8-mHC backbone (arXiv:2510.26692)."""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .model import DeltaMixer, GatedDeltaNet, Qwen38Config, Qwen38ForCausalLM, recurrent_delta


@dataclass(frozen=True)
class KDAConfig(Qwen38Config):
    # The decay bottleneck has width linear_head_dim. Match the overall GDN
    # parameter budget through the KDA output gate, without resizing the FFN.
    kda_output_rank: int = 416

    def __post_init__(self):
        super().__post_init__()
        if self.kda_output_rank <= 0:
            raise ValueError("KDA output gate rank must be positive")

    @classmethod
    def tiny(cls, *, vocab_size=49_152):
        return replace(super().tiny(vocab_size=vocab_size), kda_output_rank=16)


def kda_rule(q, k, v, raw, beta, log_rate, bias, state=None, use_cache=False):
    """Map grouped Q/K to value-head memories with a diagonal decay per head."""
    if q.is_cuda and q.size(1) > 1 and q.dtype in (torch.bfloat16, torch.float16):
        from fla.ops.kda import chunk_kda

        return chunk_kda(
            q,
            k,
            v,
            g=raw,
            beta=beta,
            A_log=log_rate,
            dt_bias=bias,
            use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True,
            initial_state=state,
            output_final_state=use_cache,
        )
    g = -log_rate.float().exp()[:, None] * F.softplus(
        raw.float() + bias.float().view(raw.shape[-2:])
    )
    return recurrent_delta(q, k, v, g, beta, state)


class KimiDeltaAttention(DeltaMixer):
    def __init__(self, base: GatedDeltaNet):
        super().__init__()
        self.cfg = cfg = base.cfg
        self.keys, self.values = base.keys, base.values
        self.qkv, self.conv = base.qkv, base.conv
        self.b, self.log_rate = base.b, base.log_rate
        self.norm, self.out = base.norm, base.out
        self.integration = None
        self.dt_bias = nn.Parameter(base.dt_bias.detach().repeat_interleave(cfg.linear_head_dim))

        def projection(rank):
            return nn.Sequential(
                nn.Linear(cfg.hidden_size, rank, bias=False),
                nn.Linear(rank, self.values, bias=False),
            )

        self.a = projection(cfg.linear_head_dim)
        self.z = projection(cfg.kda_output_rank)

    def _read(self, x, q, k, v, state, use_cache):
        raw = self.a(x).view_as(v)
        beta = self.b(x).sigmoid()
        y, state = kda_rule(q, k, v, raw, beta, self.log_rate, self.dt_bias, state, use_cache)
        gate = self.z(x).view_as(y).float().sigmoid()
        return (self.norm(y.float()) * gate).flatten(-2), state


class KDAForCausalLM(Qwen38ForCausalLM):
    def __init__(self, config):
        # Build shared weights in the original RNG order. Only new gates need initialization.
        super().__init__(config)
        for layer in self.model.layers:
            if isinstance(layer.attn, GatedDeltaNet):
                layer.attn = KimiDeltaAttention(layer.attn)
                layer.attn.a.apply(self._init_weights)
                layer.attn.z.apply(self._init_weights)
