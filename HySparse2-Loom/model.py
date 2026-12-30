"""HySparse2 attention with a Loom vector stream and per-token matrix memory."""

import math
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import Tensor, nn

from HySparse2 import HySparse2Cache, HySparse2Config, HySparse2ForCausalLM
from HySparse2.attention import (
    full_attention,
    partial_rope,
    select_indices,
    selected_attention,
    window_indices,
)
from HySparse2.attention import query_tail as _query_tail
from HySparse2.decode import StaticKV
from HySparse2.model import SwiGLU, _append

from .ports import Read, Shift, Write, initialize, unit


@dataclass(frozen=True)
class LoomConfig(HySparse2Config):
    # One ordinary vector residual path. Loom supplies the second, matrix path.
    residual_mode: Literal["standard"] = "standard"
    memory_slots: int = 16
    port_width: int = 64
    intermediate_size: int = 1856
    memory_intermediate_size: int = 896
    last_intermediate_size: int = 3264
    embed_address_norm: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.residual_mode != "standard" or self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError("Loom requires one vector stream and hidden_size = heads * head_dim")
        if self.rope_dim >= self.head_dim:
            raise ValueError("Leave non-rotary channels for Loom Q/K")
        if (
            min(
                self.memory_slots,
                self.port_width,
                self.memory_intermediate_size,
                self.last_intermediate_size,
            )
            < 1
        ):
            raise ValueError("Loom dimensions must be positive")

    @classmethod
    def tiny(cls, *, vocab_size=49152):
        return replace(
            super().tiny(vocab_size=vocab_size),
            memory_slots=8,
            port_width=16,
            intermediate_size=224,
            memory_intermediate_size=96,
            last_intermediate_size=384,
        )


@dataclass(frozen=True)
class LoomCache(HySparse2Cache):
    previous: tuple[Tensor, ...]


class Layer(nn.Module):
    def __init__(self, cfg, kind, last=False):
        super().__init__()
        self.cfg = cfg
        self.kind = kind
        self.attn_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.shift = Shift(cfg)
        self.read = Read(cfg, kv=kind in ("local", "full"))
        if kind == "local":
            self.rope_proj = nn.Linear(
                cfg.hidden_size, (cfg.num_heads + 1) * cfg.rope_dim, bias=False
            )
        if kind == "anchor":
            self.bridge = Read(cfg, query=False)
        if kind in ("local", "sparse"):
            self.gate = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.sink = nn.Parameter(torch.zeros(cfg.num_heads))
        self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.ffn_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.ffn = SwiGLU(
            replace(cfg, intermediate_size=cfg.last_intermediate_size) if last else cfg
        )
        self.write = not last
        if self.write:
            self.attn_write = Write(cfg)
            self.ffn_m = SwiGLU(replace(cfg, intermediate_size=cfg.memory_intermediate_size))
            self.ffn_write = Write(cfg)

    def _rotary(self, x, q, k, start):
        # Overwrite just the rotary channels, keeping HySparse2's head size and scale.
        cfg = self.cfg
        rotary = self.rope_proj(x).unflatten(-1, (cfg.num_heads + 1, cfg.rope_dim))
        qr, kr = partial_rope(rotary[..., :-1, :], rotary[..., -1, :], start, cfg)
        return (
            torch.cat((qr, q[..., cfg.rope_dim :]), -1),
            torch.cat((kr, k[..., cfg.rope_dim :]), -1),
        )

    def forward(
        self,
        state,
        previous=None,
        *,
        start=0,
        past=None,
        kv=None,
        indices=None,
        query_tail=None,
        ports=None,
    ):
        x, memory = state
        hidden = self.attn_norm(x)
        if ports is None:
            shifted = self.shift(hidden, memory, previous)
            q, bypass, own = self.read(hidden, shifted)
        else:
            shifted = ports.shift(self.shift, hidden, memory, previous)
            q, bypass, own = ports.read(self.read, hidden, shifted)
        if own is not None:
            k, v = own
            if self.kind == "local":
                q, k = self._rotary(hidden, q, k, start)
            kv = _append((k, v), past)
        k, v = kv
        # Keep all KV and absolute RoPE positions. The attention kernels align
        # shorter Q to the right edge of the visible KV.
        if query_tail is not None:
            q = q[:, -query_tail:]
        if self.kind == "local":
            indices = (
                past.indices()
                if isinstance(past, StaticKV)
                else window_indices(q, k.size(1), self.cfg.window_size)
            )
        if self.kind in ("local", "sparse"):
            heads = selected_attention(q, k, v, indices, self.sink, self.cfg)
        else:
            position = start if isinstance(start, Tensor) else None
            heads = full_attention(q, k, v, self.cfg, position)
            if self.kind == "anchor":
                indices = select_indices(q, k, self.cfg, position)
        if query_tail is not None and query_tail < x.size(1):
            # Only unused prefix outputs are placeholders. Preserve projection
            # and FFN shapes to avoid changing BF16 GEMM reductions.
            padded = torch.zeros_like(bypass, dtype=heads.dtype)
            padded[:, -query_tail:] = heads
            heads = padded
        if ports is not None and self.kind in ("local", "sparse"):
            heads = ports.bypass(heads, self.gate(hidden), bypass)
        else:
            if self.kind in ("local", "sparse"):
                heads = heads * self.gate(hidden).sigmoid().view_as(heads)
            heads = heads + bypass
        x = x + self.out_proj(heads.flatten(-2))
        ffn_input = self.ffn_norm(x)
        if self.write:
            if ports is None:
                attn = self.attn_write(hidden, unit(heads, 1, self.cfg.norm_eps))
                content = self.ffn_m(ffn_input).view_as(heads)
                memory = memory + (attn + self.ffn_write(ffn_input, content))
            else:
                attn = ports.write(self.attn_write, hidden, unit(heads, 1, self.cfg.norm_eps))
                content = self.ffn_m(ffn_input).view_as(heads)
                memory = ports.write(self.ffn_write, ffn_input, content, memory, attn)
        state = x + self.ffn(ffn_input), memory
        if own is not None:
            return state, kv, (hidden, shifted)
        return state, indices


class CrossBlock(nn.Module):
    def __init__(self, cfg, last):
        super().__init__()
        n = cfg.sparse_layers_per_block
        self.anchor = Layer(cfg, "anchor", last=last and n == 0)
        self.sparse_layers = nn.ModuleList(
            Layer(cfg, "sparse", last=last and i == n - 1) for i in range(n)
        )

    def forward(self, state, kv, remember, *, query_tail=None, start=0, ports=None):
        state, indices = self.anchor(
            state, remember(state), kv=kv, query_tail=query_tail, start=start, ports=ports
        )
        for layer in self.sparse_layers:
            previous = remember(state)
            if query_tail is not None and not layer.write:
                # The final layer only consumes memory. Its input is now cached.
                break
            state, _ = layer(
                state, previous, kv=kv, indices=indices, query_tail=query_tail, ports=ports
            )
        return state


class LoomModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.triton_ports = False
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.embed_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.embed_write = Write(cfg, normalize_address_input=cfg.embed_address_norm)
        self.self_decoder = nn.ModuleList(
            Layer(cfg, "full" if i == cfg.self_window_layers else "local")
            for i in range(2 * cfg.self_window_layers + 1)
        )
        self.cross_decoder = nn.ModuleList(
            CrossBlock(cfg, last=i == cfg.num_cross_blocks - 1) for i in range(cfg.num_cross_blocks)
        )
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)

    def _run(self, input_ids, cache, *, use_cache, prefill_only):
        cfg = self.config
        if input_ids.ndim != 2 or min(input_ids.shape) < 1:
            raise ValueError("Expected a nonempty [batch, time] input")
        if cache is not None and (
            len(cache.previous) != cfg.num_layers
            or len(cache.self_kv) != len(self.self_decoder)
            or len(cache.cross_kv) != len(self.cross_decoder)
            or cache.previous[0].size(0) != input_ids.size(0)
        ):
            raise ValueError("Loom cache does not match batch or depth")
        start = cache.length if cache else 0
        x = self.embed_tokens(input_ids)
        content = self.embed_proj(x).unflatten(-1, (cfg.num_heads, cfg.head_dim))
        ports = None
        if self.triton_ports and not self.training and not torch.is_grad_enabled():
            if (
                not x.is_cuda
                or content.dtype != torch.bfloat16
                or torch.cuda.get_device_capability(x.device)[0] < 8
                or (cfg.num_heads, cfg.memory_slots, cfg.head_dim) != (8, 16, 128)
            ):
                raise ValueError(
                    "Triton Loom requires SM80+ CUDA, BF16 and 8 heads / 16 slots / width 128"
                )
            from . import triton_ports as ports
        scale = math.sqrt(cfg.hidden_size) * 0.02**2
        if ports is None:
            state = x, self.embed_write(x, content / scale)
        else:
            state = x, ports.write(self.embed_write, x, content / scale)
        previous, self_kv, cross_kv = [], [], []
        history = iter(cache.previous) if cache else None

        def remember(state):
            if use_cache:
                previous.append(state[1][:, -1:].clone())
            return next(history) if history is not None else None

        # With bridge KV fixed, each cross layer can reach one position back
        # via Shift. We retain enough positions to cache every layer's last input.
        depth = cfg.num_layers - len(self.self_decoder)
        length = input_ids.size(1)
        for i, layer in enumerate(self.self_decoder):
            past = cache.self_kv[i] if cache else None
            tail = None
            if prefill_only and i >= cfg.self_window_layers:
                # Each remaining local layer reaches W-1 positions back, plus
                # one for the Shift feeding its K/V. Earlier layers feed all KV.
                remaining = len(self.self_decoder) - i - 1
                tail = _query_tail(
                    length, depth + remaining * cfg.window_size, cfg.query_chunk_size
                )
            state, pair, inputs = layer(
                state, remember(state), start=start, past=past, query_tail=tail, ports=ports
            )
            if layer.kind == "full":
                # The bridge uses the full layer's input and its normalized shifted M.
                source = inputs
            if use_cache:
                if layer.kind == "local" and pair[0].size(1) > cfg.window_size:
                    pair = tuple(t[:, -cfg.window_size :].clone() for t in pair)
                self_kv.append(pair)
        cross_tail = _query_tail(length, depth, cfg.query_chunk_size) if prefill_only else None
        for i, block in enumerate(self.cross_decoder):
            bridge = block.anchor.bridge
            _, _, pair = bridge(*source) if ports is None else ports.read(bridge, *source)
            kv = _append(pair, cache.cross_kv[i] if cache else None)
            state = block(state, kv, remember, query_tail=cross_tail, start=start, ports=ports)
            if use_cache:
                cross_kv.append(kv)
        present = LoomCache(tuple(self_kv), tuple(cross_kv), tuple(previous)) if use_cache else None
        return state[0], present

    def forward(self, input_ids, *, cache=None, use_cache=False, last_token_only=False):
        x, present = self._run(input_ids, cache, use_cache=use_cache, prefill_only=False)
        return self.norm(x[:, -1:] if last_token_only else x), present

    @torch.no_grad()
    def prefill(self, input_ids, cache=None):
        """Build the complete cache without computing unused prefix attention."""
        return self._run(input_ids, cache, use_cache=True, prefill_only=True)[1]


class LoomForCausalLM(HySparse2ForCausalLM):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.model = LoomModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(initialize)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
