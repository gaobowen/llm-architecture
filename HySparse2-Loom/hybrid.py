"""P4: Loom at the full self-attention layer and cross anchors, mHC elsewhere."""

from dataclasses import dataclass, replace

import torch
from torch import nn

from HySparse2 import HySparse2Config, HySparse2ForCausalLM
from HySparse2.attention import query_tail
from HySparse2.model import SelfLayer, SparseLayer, _append

from .model import Layer, LoomCache
from .ports import Write, initialize, unit


@dataclass(frozen=True)
class HybridLoomConfig(HySparse2Config):
    memory_slots: int = 16
    port_width: int = 64
    loom_intermediate_size: int = 1856
    memory_intermediate_size: int = 896
    # Only the last anchor has no memory FFN. Match the 305M parameter budget here.
    last_intermediate_size: int = 2864

    def __post_init__(self):
        super().__post_init__()
        if self.num_streams < 2 or self.hidden_size != self.num_heads * self.head_dim:
            raise ValueError("Hybrid Loom requires mHC and hidden_size = heads * head_dim")
        if (
            min(
                self.memory_slots,
                self.port_width,
                self.loom_intermediate_size,
                self.memory_intermediate_size,
                self.last_intermediate_size,
            )
            <= 0
        ):
            raise ValueError("Hybrid Loom widths must be positive")

    @classmethod
    def tiny(cls, *, vocab_size=49152):
        return replace(
            super().tiny(vocab_size=vocab_size),
            memory_slots=8,
            port_width=16,
            loom_intermediate_size=224,
            memory_intermediate_size=96,
            last_intermediate_size=320,
        )


def _merge(streams, before, after):
    # Send only the Loom update back to the streams. Their pairwise differences
    # survive the boundary. The vector path sees their mean at the next Loom site.
    return streams + (after - before).unsqueeze(-2)


class HybridCrossBlock(nn.Module):
    def __init__(self, cfg, loom_cfg, last):
        super().__init__()
        self.anchor = Layer(loom_cfg, "anchor", last=last)
        self.sparse_layers = nn.ModuleList(
            SparseLayer(cfg) for _ in range(cfg.sparse_layers_per_block)
        )

    def forward(self, streams, memory, kv, previous, start, *, memory_only=False):
        x = streams.mean(dim=-2)
        (y, memory), ids = self.anchor((x, memory), previous, start=start, kv=kv)
        if memory_only:
            return streams, memory
        streams = _merge(streams, x, y)
        for layer in self.sparse_layers:
            streams = layer(streams, kv, ids)
        return streams, memory


class HybridLoomModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        loom_cfg = replace(cfg, intermediate_size=cfg.loom_intermediate_size)
        self.self_decoder = nn.ModuleList(
            Layer(loom_cfg, "full") if i == cfg.self_window_layers else SelfLayer(cfg, local=True)
            for i in range(2 * cfg.self_window_layers + 1)
        )
        # Initialize memory once at the first Loom site from its normalized input.
        self.memory_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.memory_write = Write(loom_cfg)
        self.cross_decoder = nn.ModuleList(
            HybridCrossBlock(cfg, loom_cfg, i == cfg.num_cross_blocks - 1)
            for i in range(cfg.num_cross_blocks)
        )
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)

    def _run(self, input_ids, cache, *, use_cache, prefill_only):
        cfg = self.config
        if input_ids.ndim != 2 or min(input_ids.shape) < 1:
            raise ValueError("Expected nonempty [batch, time] input")
        if cache is not None and (
            len(cache.self_kv) != len(self.self_decoder)
            or len(cache.cross_kv) != len(self.cross_decoder)
            or len(getattr(cache, "previous", ())) != 1 + cfg.num_cross_blocks
            or cache.previous[0].size(0) != input_ids.size(0)
        ):
            raise ValueError("Hybrid Loom cache does not match batch or depth")
        start = cache.length if cache is not None else 0
        previous, self_kv, cross_kv = [], [], []
        history = iter(cache.previous) if cache is not None else None

        def remember(memory):
            if use_cache:
                previous.append(memory[:, -1:].clone())
            return next(history) if history is not None else None

        streams = self.embed_tokens(input_ids).unsqueeze(-2).expand(-1, -1, cfg.num_streams, -1)
        for i, layer in enumerate(self.self_decoder):
            past = cache.self_kv[i] if cache is not None else None
            tail = None
            if prefill_only and i >= cfg.self_window_layers:
                # Keep enough queries for the local KV and one Shift per later anchor.
                remaining = len(self.self_decoder) - i - 1
                needed = cfg.num_cross_blocks + remaining * (cfg.window_size - 1)
                tail = query_tail(input_ids.size(1), needed, cfg.query_chunk_size)
            if i == cfg.self_window_layers:
                x = streams.mean(dim=-2)
                hidden = unit(x, 1, cfg.norm_eps)
                content = self.memory_proj(hidden).unflatten(-1, (cfg.num_heads, cfg.head_dim))
                memory = self.memory_write(hidden, content)
                (y, memory), pair, source = layer(
                    (x, memory), remember(memory), start=start, past=past, query_tail=tail
                )
                streams = _merge(streams, x, y)
            else:
                streams, pair, _ = layer(streams, start, past, tail)
                if use_cache and pair[0].size(1) > cfg.window_size:
                    pair = tuple(t[:, -cfg.window_size :].clone() for t in pair)
            if use_cache:
                self_kv.append(pair)

        if prefill_only:
            # The two bridges always use the full, pre-attention input from layer 6.
            # Only the anchor Shift operations can read a preceding matrix.
            streams = streams[:, -cfg.num_cross_blocks :]
            memory = memory[:, -cfg.num_cross_blocks :]
        for i, block in enumerate(self.cross_decoder):
            _, _, pair = block.anchor.bridge(*source)
            kv = _append(pair, cache.cross_kv[i] if cache is not None else None)
            if use_cache:
                cross_kv.append(kv)
            prior = remember(memory)
            if prefill_only and i == cfg.num_cross_blocks - 1:
                break  # Last anchor only reads memory. Its input is already cached.
            streams, memory = block(
                streams,
                memory,
                kv,
                prior,
                start,
                memory_only=prefill_only and i == cfg.num_cross_blocks - 2,
            )
        present = LoomCache(tuple(self_kv), tuple(cross_kv), tuple(previous)) if use_cache else None
        return streams, present

    def forward(self, input_ids, *, cache=None, use_cache=False, last_token_only=False):
        streams, present = self._run(input_ids, cache, use_cache=use_cache, prefill_only=False)
        if last_token_only:
            streams = streams[:, -1:]
        return self.norm(streams.mean(dim=-2)), present

    @torch.no_grad()
    def prefill(self, input_ids, cache=None):
        return self._run(input_ids, cache, use_cache=True, prefill_only=True)[1]


class HybridLoomForCausalLM(HySparse2ForCausalLM):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.model = HybridLoomModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(initialize)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
