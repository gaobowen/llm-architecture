"""Dense, decoder-only HySparse2 for causal language modeling."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import (
    full_attention,
    partial_rope,
    query_tail,
    select_indices,
    selected_attention,
    window_indices,
)
from .config import HySparse2Config
from .decode import StaticDecoder, StaticKV
from .mhc import HyperConnection, ResidualState

KV = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class HySparse2Cache:
    """Only self-layer KV and one bridged KV pair per cross block survive decoding."""

    self_kv: tuple[KV, ...]
    cross_kv: tuple[KV, ...]

    @property
    def length(self) -> int:
        return self.cross_kv[0][0].size(1)


@dataclass
class CausalLMOutput:
    logits: Tensor
    loss: Tensor | None = None
    cache: HySparse2Cache | None = None


class SwiGLU(nn.Module):
    def __init__(self, cfg: HySparse2Config):
        super().__init__()
        self.gate_up = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class KVProjection(nn.Module):
    """A single KV head shared by all query heads (MQA)."""

    def __init__(self, cfg: HySparse2Config):
        super().__init__()
        self.proj = nn.Linear(cfg.hidden_size, 2 * cfg.head_dim, bias=False)

    def forward(self, hidden: Tensor) -> KV:
        return self.proj(hidden).chunk(2, dim=-1)


def _append(kv: KV, previous: KV | StaticKV | None) -> KV:
    if isinstance(previous, StaticKV):
        return previous.append(kv)
    if previous is None:
        return kv
    return torch.cat((previous[0], kv[0]), dim=1), torch.cat((previous[1], kv[1]), dim=1)


class DecoderLayer(nn.Module):
    """Pre-norm residual block. K/V projection belongs to the caller."""

    def __init__(self, cfg: HySparse2Config, *, gated: bool):
        super().__init__()
        self.cfg = cfg
        width = cfg.num_heads * cfg.head_dim
        self.attn_residual = HyperConnection(cfg)
        self.attn_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.q_proj = nn.Linear(cfg.hidden_size, width, bias=False)
        self.out_proj = nn.Linear(width, cfg.hidden_size, bias=False)
        self.gate = nn.Linear(cfg.hidden_size, width, bias=False) if gated else None
        self.sink = nn.Parameter(torch.zeros(cfg.num_heads)) if gated else None
        self.ffn_residual = HyperConnection(cfg)
        self.ffn_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def prepare(self, x: Tensor) -> tuple[Tensor, ResidualState]:
        branch, state = self.attn_residual(x)
        return self.attn_norm(branch), state

    def query(self, normed: Tensor) -> Tensor:
        return self.q_proj(normed).unflatten(-1, (self.cfg.num_heads, self.cfg.head_dim))

    def finish(self, state: ResidualState, normed: Tensor, output: Tensor) -> Tensor:
        output = output.flatten(-2)
        if self.gate is not None:
            output = output * self.gate(normed).sigmoid()
        x = state.add(self.out_proj(output))
        branch, state = self.ffn_residual(x)
        return state.add(self.ffn(self.ffn_norm(branch)))


class SelfLayer(DecoderLayer):
    def __init__(self, cfg: HySparse2Config, *, local: bool):
        super().__init__(cfg, gated=local)
        self.local = local
        self.kv_proj = KVProjection(cfg)

    def forward(
        self, x: Tensor, start: int | Tensor, past: KV | StaticKV | None, tail=None
    ) -> tuple[Tensor, KV, Tensor]:
        normed, state = self.prepare(x)
        q = self.query(normed)
        k, v = self.kv_proj(normed)
        if self.local:
            q, k = partial_rope(q, k, start, self.cfg)
        k, v = _append((k, v), past)
        if tail == 0:
            # Final local KV (or the only full layer's KV) is all prefill needs.
            return x, (k, v), normed
        if tail is not None:
            q = q[:, -tail:]
        if self.local:
            ids = (
                past.indices()
                if isinstance(past, StaticKV)
                else window_indices(q, k.size(1), self.cfg.window_size)
            )
            output = selected_attention(q, k, v, ids, self.sink, self.cfg)
        else:
            output = full_attention(q, k, v, self.cfg, start if isinstance(start, Tensor) else None)
        if tail is not None and tail < x.size(1):
            # Preserve the original shapes for BF16 projections and FFNs.
            padded = output.new_zeros((x.size(0), x.size(1), *output.shape[2:]))
            padded[:, -tail:] = output
            output = padded
        return self.finish(state, normed, output), (k, v), normed


class AnchorLayer(DecoderLayer):
    def __init__(self, cfg: HySparse2Config):
        super().__init__(cfg, gated=False)
        self.bridge = KVProjection(cfg)

    def forward(self, x: Tensor, kv: KV, position=None) -> tuple[Tensor, Tensor]:
        normed, state = self.prepare(x)
        q = self.query(normed)
        k, v = kv
        output = full_attention(q, k, v, self.cfg, position)
        indices = select_indices(q, k, self.cfg, position)
        return self.finish(state, normed, output), indices


class SparseLayer(DecoderLayer):
    def __init__(self, cfg: HySparse2Config):
        super().__init__(cfg, gated=True)

    def forward(self, x: Tensor, kv: KV, indices: Tensor) -> Tensor:
        normed, state = self.prepare(x)
        q = self.query(normed)
        output = selected_attention(q, *kv, indices, self.sink, self.cfg)
        return self.finish(state, normed, output)


class CrossBlock(nn.Module):
    def __init__(self, cfg: HySparse2Config):
        super().__init__()
        self.anchor = AnchorLayer(cfg)
        self.sparse_layers = nn.ModuleList(
            SparseLayer(cfg) for _ in range(cfg.sparse_layers_per_block)
        )

    def forward(self, x: Tensor, kv: KV, position=None) -> Tensor:
        x, indices = self.anchor(x, kv, position)
        for layer in self.sparse_layers:
            x = layer(x, kv, indices)
        return x


class HySparse2Model(nn.Module):
    def __init__(self, config: HySparse2Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.self_decoder = nn.ModuleList(
            SelfLayer(config, local=i != config.self_window_layers)
            for i in range(2 * config.self_window_layers + 1)
        )
        self.cross_decoder = nn.ModuleList(
            CrossBlock(config) for _ in range(config.num_cross_blocks)
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.stream_readout: nn.Module | None = None

    def _self_decode(
        self,
        input_ids: Tensor,
        cache: HySparse2Cache | None,
        retain_self_kv: bool,
        *,
        prefill_only=False,
    ) -> tuple[Tensor, tuple[KV, ...], tuple[KV, ...]]:
        if input_ids.ndim != 2 or min(input_ids.shape) < 1:
            raise ValueError("input_ids must have shape [batch, time] with nonempty dimensions")
        if cache is not None and (
            len(cache.self_kv) != len(self.self_decoder)
            or len(cache.cross_kv) != len(self.cross_decoder)
            or cache.cross_kv[0][0].size(0) != input_ids.size(0)
        ):
            raise ValueError("Cache does not match decoder depth or batch size")
        start = cache.length if cache is not None else 0
        x = self.embed_tokens(input_ids).unsqueeze(-2).expand(-1, -1, self.config.num_streams, -1)
        self_kv = []
        source = None
        for i, layer in enumerate(self.self_decoder):
            past = cache.self_kv[i] if cache is not None else None
            tail = None
            if prefill_only and i >= self.config.self_window_layers:
                # The last local layer needs W inputs for its KV. Each earlier
                # local layer extends that dependency by W-1, without a Shift.
                remaining = len(self.self_decoder) - i - 1
                tail = (
                    query_tail(
                        x.size(1),
                        1 + remaining * (self.config.window_size - 1),
                        self.config.query_chunk_size,
                    )
                    if remaining
                    else 0
                )
            x, (k, v), normed = layer(x, start, past, tail)
            if not layer.local:
                # Bridge the full layer's normalized INPUT, not its output or projected KV.
                source = normed
            if retain_self_kv:
                if layer.local and k.size(1) > self.config.window_size:
                    # Slices alone would keep the entire prefill backing storage alive.
                    k = k[:, -self.config.window_size :].clone()
                    v = v[:, -self.config.window_size :].clone()
                self_kv.append((k, v))

        assert source is not None  # exactly one self-decoder full-attention layer
        cross_kv = tuple(
            _append(block.anchor.bridge(source), cache.cross_kv[i] if cache is not None else None)
            for i, block in enumerate(self.cross_decoder)
        )
        return x, tuple(self_kv), cross_kv

    @torch.no_grad()
    def prefill(self, input_ids: Tensor, cache: HySparse2Cache | None = None) -> HySparse2Cache:
        """Build or extend KV only. No cross-decoder attention or FFN is evaluated."""
        _, self_kv, cross_kv = self._self_decode(
            input_ids, cache, retain_self_kv=True, prefill_only=True
        )
        return HySparse2Cache(self_kv, cross_kv)

    def forward(
        self,
        input_ids: Tensor,
        *,
        cache: HySparse2Cache | None = None,
        use_cache: bool = False,
        last_token_only: bool = False,
    ) -> tuple[Tensor, HySparse2Cache | None]:
        x, self_kv, cross_kv = self._self_decode(input_ids, cache, retain_self_kv=use_cache)
        # Only the final query needs to traverse the cross-decoder for next-token prediction.
        if last_token_only:
            x = x[:, -1:]
        for block, kv in zip(self.cross_decoder, cross_kv, strict=True):
            x = block(x, kv, cache.position if isinstance(cache, StaticDecoder) else None)
        present = HySparse2Cache(self_kv, cross_kv) if use_cache else None
        # Keep all streams across the decoder boundary. Only the readout collapses them.
        hidden = x.mean(dim=-2) if self.stream_readout is None else self.stream_readout(x)
        return self.norm(hidden), present


class HySparse2ForCausalLM(nn.Module):
    def __init__(self, config: HySparse2Config):
        super().__init__()
        self.config = config
        self.model = HySparse2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def prefill(self, input_ids: Tensor, cache: HySparse2Cache | None = None) -> HySparse2Cache:
        """Cache a prefix without producing logits. Pass only new tokens on the next call."""
        return self.model.prefill(input_ids, cache)

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        *,
        cache: HySparse2Cache | None = None,
        use_cache: bool = False,
        last_token_only: bool = False,
    ) -> CausalLMOutput:
        """Pass unshifted labels (e.g. input_ids) for next-token loss. -100 ignores a target."""
        if labels is not None:
            if cache is not None or last_token_only:
                raise ValueError("Loss requires a complete sequence without a past cache")
            if labels.shape != input_ids.shape or labels.ndim != 2 or labels.size(1) < 2:
                raise ValueError("labels must match input_ids and cover at least two tokens")
        hidden, present = self.model(
            input_ids, cache=cache, use_cache=use_cache, last_token_only=last_token_only
        )
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].reshape(-1), ignore_index=-100
            )
        return CausalLMOutput(logits, loss, present)
