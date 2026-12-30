"""Multi-query attention. Q is [batch, time, heads, dim], K/V are [batch, time, dim]."""

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import HySparse2Config


def partial_rope(
    q: Tensor, k: Tensor, start: int | Tensor, cfg: HySparse2Config
) -> tuple[Tensor, Tensor]:
    """Rotate only the first rope_dim channels of SWA queries and keys."""
    dim = cfg.rope_dim
    freq = cfg.rope_theta ** (-torch.arange(0, dim, 2, device=q.device, dtype=torch.float32) / dim)
    positions = torch.arange(q.size(1), device=q.device) + start
    angles = positions[:, None] * freq
    cos, sin = (f(angles)[None, :, None, :].to(q.dtype) for f in (torch.cos, torch.sin))

    def rotate(x: Tensor) -> Tensor:
        a, b = x[..., :dim].chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., dim:]), dim=-1)

    return rotate(q), rotate(k.unsqueeze(2)).squeeze(2)


def _full_chunk(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    # Queries are the suffix of the visible prefix. is_causal alone is upper-left aligned.
    length, total = q.size(1), k.size(1)
    mask = None
    if 1 < length < total:
        pos = torch.arange(total, device=q.device)
        mask = pos[None, :] <= pos[-length:, None]
    output = F.scaled_dot_product_attention(
        q.transpose(1, 2), k[:, None], v[:, None], attn_mask=mask, is_causal=length == total
    )
    return output.transpose(1, 2)


def query_tail(length: int, needed: int, chunk: int) -> int:
    """Remove only complete query tiles so the last partial tile stays unchanged."""
    return length - max(0, (length - needed) // chunk) * chunk


def full_attention(q: Tensor, k: Tensor, v: Tensor, cfg: HySparse2Config, position=None) -> Tensor:
    """Exact differentiable attention, with bounded query tiles even on the math backend."""
    if position is not None:
        # Single query with a device-side cursor. Mask unused capacity on every replay.
        mask = torch.arange(k.size(1), device=k.device) <= position
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k[:, None], v[:, None], attn_mask=mask[None, :]
        ).transpose(1, 2)
    if q.size(1) <= cfg.query_chunk_size:
        return _full_chunk(q, k, v)
    chunks = []
    end = k.size(1) - q.size(1)
    for queries in q.split(cfg.query_chunk_size, dim=1):
        end += queries.size(1)
        chunks.append(_run_chunk(_full_chunk, queries, k[:, :end], v[:, :end]))
    return torch.cat(chunks, dim=1)


def window_indices(q: Tensor, length: int, window: int) -> Tensor:
    """Newest first, including the current token. A negative index means padding."""
    pos = torch.arange(length - q.size(1), length, device=q.device)
    ids = pos[:, None] - torch.arange(min(window, length), device=q.device)
    return ids.clamp_min_(-1).expand(q.size(0), -1, -1)


def _global_indices(
    q: Tensor, k: Tensor, cfg: HySparse2Config, count: int, position=None
) -> Tensor:
    """Two passes over the prefix: normalize per head, then merge the best distant keys."""
    batch, length, heads, dim = q.shape
    end = k.size(1)
    pos = torch.arange(end - length, end, device=q.device) if position is None else position
    queries = q.float().flatten(1, 2) * (dim**-0.5)

    def scores(start: int, stop: int) -> Tensor:
        tile = queries.bmm(k[:, start:stop].float().transpose(1, 2))
        return tile.view(batch, length, heads, -1)

    # The denominator includes the window. Exclude local keys only when ranking.
    log_z = q.new_full((batch, length, heads), -torch.inf, dtype=torch.float32)
    for start in range(0, end, cfg.key_chunk_size):
        stop = min(start + cfg.key_chunk_size, end)
        logits = scores(start, stop)
        future = torch.arange(start, stop, device=q.device)[None, :] > pos[:, None]
        logits.masked_fill_(future[:, None, :], -torch.inf)
        log_z = torch.logaddexp(log_z, logits.logsumexp(dim=-1))

    best = log_z.new_empty(batch, length, 0)
    indices = pos.new_empty(batch, length, 0)
    for start in range(0, end - cfg.window_size, cfg.key_chunk_size):
        stop = min(start + cfg.key_chunk_size, end - cfg.window_size)
        ids = torch.arange(start, stop, device=q.device)
        # One shared set of positions for all MQA heads. Max log probability
        # and max probability induce the same ordering.
        importance = (scores(start, stop) - log_z[..., None]).amax(dim=2)
        importance.masked_fill_(ids[None, :] > pos[:, None] - cfg.window_size, -torch.inf)
        candidates = torch.cat((best, importance), dim=-1)
        candidate_ids = torch.cat((indices, ids.expand(batch, length, -1)), dim=-1)
        # Stable Top-K: tied scores keep the earlier position regardless of tile
        # boundaries or how far the rest of the batch extends into the future.
        if candidates.size(-1) <= count:
            best, indices = candidates, candidate_ids
        else:
            choice = candidates.argsort(dim=-1, descending=True, stable=True)[..., :count]
            best = candidates.gather(-1, choice)
            indices = candidate_ids.gather(-1, choice)
    return indices.masked_fill_(~best.isfinite(), -1)


@torch.no_grad()
def select_indices(q: Tensor, k: Tensor, cfg: HySparse2Config, position=None) -> Tensor:
    """Return [batch, queries, window + top_k] indices, capped by the KV length."""
    total = k.size(1)
    if position is not None:
        # Match the newest-first dense fallback even when a replay crosses W + K.
        span = min(total, cfg.window_size + cfg.top_k)
        dense = (position - torch.arange(span, device=q.device)).clamp_min(-1)
        dense = dense.expand(q.size(0), 1, -1)
        if not cfg.top_k or total <= span:
            return dense
        with torch.autocast(device_type=q.device.type, enabled=False):
            far = _global_indices(q, k, cfg, cfg.top_k, position)
        sparse = torch.cat((dense[..., : cfg.window_size], far), -1)
        return torch.where(position < span, dense, sparse)
    if cfg.top_k == 0 or total <= cfg.window_size + cfg.top_k:
        return window_indices(q, total, cfg.window_size + cfg.top_k)
    result = []
    end = total - q.size(1)
    # Ranking is discrete. Recompute in FP32 without retaining the anchor's score graph.
    with torch.autocast(device_type=q.device.type, enabled=False):
        for queries in q.split(cfg.query_chunk_size, dim=1):
            end += queries.size(1)
            if end <= cfg.window_size + cfg.top_k:
                ids = window_indices(queries, end, end)
                ids = F.pad(ids, (0, cfg.window_size + cfg.top_k - end), value=-1)
            else:
                local = window_indices(queries, end, cfg.window_size)
                distant = _global_indices(queries, k[:, :end], cfg, cfg.top_k)
                ids = torch.cat((local, distant), dim=-1)
            result.append(ids)
    return torch.cat(result, dim=1)


def _selected_chunk(q: Tensor, k: Tensor, v: Tensor, indices: Tensor, sink: Tensor) -> Tensor:
    batch = torch.arange(q.size(0), device=q.device)[:, None, None]
    # Masked slots contribute zero, but indexing backward still groups
    # their gradients by address. Avoid sending them all to KV row zero.
    fallback = torch.arange(indices.size(-1), device=indices.device) % k.size(1)
    safe = torch.where(indices >= 0, indices, fallback)
    # Gather once per query, not once per head. Shapes are [B, chunk, candidates, D].
    keys, values = k[batch, safe], v[batch, safe]
    scores = (q @ keys.transpose(-1, -2)) * (q.size(-1) ** -0.5)
    scores = scores.masked_fill(indices[:, :, None, :] < 0, -torch.inf)
    # The sink is an extra softmax logit with value zero, not a real token.
    bias = sink.to(scores.dtype)[None, None, :, None].expand(*scores.shape[:-1], 1)
    weights = torch.cat((scores, bias), dim=-1).softmax(-1, dtype=torch.float32)
    return weights[..., :-1].to(values.dtype) @ values


def _run_chunk(fn, *args: Tensor) -> Tensor:
    # Avoid keeping every gathered KV tile / SDPA fallback mask alive until backward.
    if torch.is_grad_enabled() and any(arg.requires_grad for arg in args):
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


def selected_attention(
    q: Tensor, k: Tensor, v: Tensor, indices: Tensor, sink: Tensor, cfg: HySparse2Config
) -> Tensor:
    if q.size(1) <= cfg.query_chunk_size:
        return _selected_chunk(q, k, v, indices, sink)
    chunks = []
    for start in range(0, q.size(1), cfg.query_chunk_size):
        span = slice(start, start + cfg.query_chunk_size)
        chunks.append(_run_chunk(_selected_chunk, q[:, span], k, v, indices[:, span], sink))
    return torch.cat(chunks, dim=1)
