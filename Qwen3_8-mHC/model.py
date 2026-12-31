"""Scaled Qwen3.8 text decoder. Each fourth layer uses gated full attention."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from HySparse2 import HySparse2ForCausalLM
from HySparse2.mhc import HyperConnection
from HySparse2.model import SwiGLU


@dataclass(frozen=True)
class Qwen38Config:
    vocab_size: int = 49_152
    hidden_size: int = 1024
    intermediate_size: int = 2704
    num_layers: int = 20
    num_heads: int = 6
    num_kv_heads: int = 1
    head_dim: int = 192
    rope_dim: int = 48
    rope_theta: float = 10_000_000.0
    linear_key_heads: int = 3
    linear_value_heads: int = 9
    linear_head_dim: int = 128
    conv_kernel: int = 4
    norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    residual_mode: Literal["mhc", "mhc_identity", "standard"] = "mhc"
    mhc_streams: int = 4
    sinkhorn_iterations: int = 20

    def __post_init__(self):
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_heads",
            "num_kv_heads",
            "head_dim",
            "rope_theta",
            "linear_key_heads",
            "linear_value_heads",
            "linear_head_dim",
            "norm_eps",
            "sinkhorn_iterations",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.num_layers <= 0 or self.num_layers % 4:
            raise ValueError("Expected complete groups of three GDN layers and one full layer")
        if self.linear_value_heads % self.linear_key_heads or self.num_heads % self.num_kv_heads:
            raise ValueError("Invalid head grouping")
        if self.rope_dim % 2 or not 0 < self.rope_dim <= self.head_dim:
            raise ValueError("rotary dimension must be positive, even and at most head_dim")
        if self.conv_kernel < 2 or self.mhc_streams < 2:
            raise ValueError("Expected at least two convolution taps and two mHC streams")
        if self.residual_mode not in ("mhc", "mhc_identity", "standard"):
            raise ValueError("Unsupported residual mode")

    @property
    def num_streams(self):
        return 1 if self.residual_mode == "standard" else self.mhc_streams

    @classmethod
    def tiny(cls, *, vocab_size=49_152):
        return cls(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=160,
            num_layers=4,
            num_heads=2,
            head_dim=32,
            rope_dim=8,
            linear_key_heads=1,
            linear_value_heads=3,
            linear_head_dim=16,
        )


@dataclass(frozen=True)
class QwenCache:
    # GDN stores convolution history and one or two states. Full layers store K/V.
    layers: tuple[tuple[Tensor, Tensor | tuple[Tensor, Tensor]], ...]
    length: int


def normalized_heads(t, group):
    t = t.float()
    t = t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)
    return t.repeat_interleave(group, dim=2)


def recurrent_delta(q, k, v, g, beta, state=None, *, gates=None):
    """Differentiable reference for small CPU tests and one-token decoding."""
    dtype = v.dtype
    group = v.size(2) // q.size(2)
    q = normalized_heads(q, group) * (q.size(-1) ** -0.5)
    k = normalized_heads(k, group)
    if state is None:
        state = q.new_zeros(q.size(0), q.size(2), q.size(-1), v.size(-1))
        if gates is not None:
            state = (state, torch.zeros_like(state))
    if gates is not None:
        gamma, lam = gates
        state, slow = state
    # GDN broadcasts one decay per head. KDA assigns one per key channel.
    if g.ndim == 3:
        g = g.unsqueeze(-1)
    outputs = []
    for i in range(q.size(1)):
        state = state * g[:, i].float().exp().unsqueeze(-1)
        key = k[:, i, :, :, None]
        error = v[:, i].float() - (state * key).sum(-2)
        state = state + key * (error * beta[:, i, :, None].float()).unsqueeze(-2)
        read = state
        if gates is not None:
            # Integral DeltaNet, Eqs. 6-7. Only the readout mixes the states.
            slow = torch.lerp(slow, state, lam[:, i].unsqueeze(-1))
            read = torch.lerp(slow, state, gamma[:, i].unsqueeze(-1))
        outputs.append((read * q[:, i, :, :, None]).sum(-2))
    if gates is not None:
        state = (state, slow)
    return torch.stack(outputs, dim=1).to(dtype), state


def delta_rule(q, k, v, g, beta, state, use_cache):
    if q.is_cuda and q.size(1) > 1 and q.dtype in (torch.bfloat16, torch.float16):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        return chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=use_cache,
            use_qk_l2norm_in_kernel=True,
        )
    return recurrent_delta(q, k, v, g, beta, state)


class DeltaMixer(nn.Module):
    """Causal projection and convolution shared by GDN and KDA."""

    integration: nn.Module | None

    def forward(self, x, past, start, use_cache):
        if (
            self.integration is not None
            and x.is_cuda
            and torch.is_grad_enabled()
            and past is None
            and not use_cache
        ):
            # Recompute the two-state mixer during backward to bound activation memory.
            return checkpoint(self._mix, x, None, False, use_reentrant=False)
        return self._mix(x, past, use_cache)

    def _mix(self, x, past, use_cache):
        cfg = self.cfg
        history = cfg.conv_kernel - 1
        raw = self.qkv(x).transpose(1, 2)
        padded = F.pad(raw, (history, 0)) if past is None else torch.cat((past[0], raw), dim=-1)
        qkv = F.silu(self.conv(padded)).transpose(1, 2)
        q, k, v = (
            t.unflatten(-1, (-1, cfg.linear_head_dim)).contiguous()
            for t in qkv.split((self.keys, self.keys, self.values), dim=-1)
        )
        state = None if past is None else past[1]
        y, state = self._read(x, q, k, v, state, use_cache)
        cache = (padded[..., -history:].clone(), state) if use_cache else None
        return self.out(y.to(x.dtype)), cache


class GatedDeltaNet(DeltaMixer):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.keys = cfg.linear_key_heads * cfg.linear_head_dim
        self.values = cfg.linear_value_heads * cfg.linear_head_dim
        channels = 2 * self.keys + self.values
        self.qkv = nn.Linear(cfg.hidden_size, channels, bias=False)
        self.conv = nn.Conv1d(channels, channels, cfg.conv_kernel, groups=channels, bias=False)
        self.z = nn.Linear(cfg.hidden_size, self.values, bias=False)
        self.a = nn.Linear(cfg.hidden_size, cfg.linear_value_heads, bias=False)
        self.b = nn.Linear(cfg.hidden_size, cfg.linear_value_heads, bias=False)
        self.log_rate = nn.Parameter(torch.empty(cfg.linear_value_heads).uniform_(0.01, 16).log())
        self.dt_bias = nn.Parameter(torch.ones(cfg.linear_value_heads))
        self.norm = nn.RMSNorm(cfg.linear_head_dim, eps=cfg.norm_eps)
        self.out = nn.Linear(self.values, cfg.hidden_size, bias=False)
        self.integration = None

    def _read(self, x, q, k, v, state, use_cache):
        g = -self.log_rate.float().exp() * F.softplus(self.a(x).float() + self.dt_bias.float())
        beta = self.b(x).sigmoid()
        if self.integration is None:
            y, state = delta_rule(q, k, v, g, beta, state, use_cache)
        else:
            y, state = self.integration(x, q, k, v, g, beta, state, use_cache)
        z = self.z(x).view_as(y)
        y = (self.norm(y.float()) * F.silu(z.float())).flatten(-2)
        return y, state


class GatedAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q_gate = nn.Linear(cfg.hidden_size, 2 * cfg.num_heads * cfg.head_dim, bias=False)
        self.k = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.norm_eps)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.norm_eps)
        self.out = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x, past, start, use_cache):
        cfg = self.cfg
        q, gate = self.q_gate(x).unflatten(-1, (cfg.num_heads, 2 * cfg.head_dim)).chunk(2, -1)
        k = self.k(x).unflatten(-1, (cfg.num_kv_heads, cfg.head_dim))
        v = self.v(x).unflatten(-1, (cfg.num_kv_heads, cfg.head_dim)).transpose(1, 2)
        freq = cfg.rope_theta ** (-torch.arange(0, cfg.rope_dim, 2, device=x.device) / cfg.rope_dim)
        pos = torch.arange(start, start + x.size(1), device=x.device)
        angles = pos[:, None, None] * freq
        cos, sin = angles.cos(), angles.sin()

        def rotate(t):
            left, right = t[..., : cfg.rope_dim].float().chunk(2, -1)
            prefix = torch.cat((left * cos - right * sin, right * cos + left * sin), -1)
            return torch.cat((prefix, t[..., cfg.rope_dim :]), -1).to(v.dtype).transpose(1, 2)

        q, k = rotate(self.q_norm(q)), rotate(self.k_norm(k))
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        # Non-square SDPA is upper-left causal. A cached suffix needs the offset.
        mask = None
        if start and x.size(1) > 1:
            mask = torch.arange(k.size(2), device=x.device) <= pos[:, None]
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=not start, enable_gqa=True
        ).transpose(1, 2)
        return self.out((y * gate.sigmoid()).flatten(-2)), (k, v) if use_cache else None


class Layer(nn.Module):
    def __init__(self, cfg, full):
        super().__init__()
        self.attn_residual = HyperConnection(cfg)
        self.attn_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.attn = GatedAttention(cfg) if full else GatedDeltaNet(cfg)
        self.ffn_residual = HyperConnection(cfg)
        self.ffn_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, past, start, use_cache):
        branch, skip = self.attn_residual(x)
        update, present = self.attn(self.attn_norm(branch), past, start, use_cache)
        branch, skip = self.ffn_residual(skip.add(update))
        return skip.add(self.ffn(self.ffn_norm(branch))), present


class Qwen38Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Layer(cfg, (i + 1) % 4 == 0) for i in range(cfg.num_layers))
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)

    def forward(self, input_ids, *, cache=None, use_cache=False, last_token_only=False):
        if input_ids.ndim != 2 or min(input_ids.shape) < 1:
            raise ValueError("Expected nonempty [batch, time] input")
        if cache is not None and (
            len(cache.layers) != len(self.layers) or cache.layers[0][0].size(0) != input_ids.size(0)
        ):
            raise ValueError("Cache depth or batch mismatch")
        start = cache.length if cache else 0
        x = self.embed_tokens(input_ids).unsqueeze(-2).expand(-1, -1, self.config.num_streams, -1)
        states = []
        for i, layer in enumerate(self.layers):
            x, state = layer(x, cache.layers[i] if cache else None, start, use_cache)
            if use_cache:
                states.append(state)
        if last_token_only:
            x = x[:, -1:]
        present = QwenCache(tuple(states), start + input_ids.size(1)) if use_cache else None
        return self.norm(x.mean(-2)), present

    @torch.no_grad()
    def prefill(self, input_ids, cache=None):
        return self(input_ids, cache=cache, use_cache=True)[1]


class Qwen38ForCausalLM(HySparse2ForCausalLM):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.model = Qwen38Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
