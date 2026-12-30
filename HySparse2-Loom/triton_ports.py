"""Optional inference kernels for BF16 Loom (8 heads, 16 slots, head width 128).

The native projection and RMSNorm paths retain their original accumulation order.
Explicit BF16 boundaries below match the separate PyTorch pointwise operations.
"""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice

from .ports import unit


@triton.jit
def _bf(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _gate(x):
    return _bf(libdevice.div_rn(1.0, 1.0 + libdevice.exp(-x.to(tl.float32))))


@triton.jit
def _shift(M, PREV, G, OUT, T, HAS_PREV: tl.constexpr):
    # One program per token. Never read the previous row of a different sequence.
    i = tl.program_id(0)
    s = tl.arange(0, 16)
    d = tl.arange(0, 128)
    offsets = s[:, None] * 128 + d[None, :]
    current = tl.load(M + i * 2048 + offsets).to(tl.float32)
    if HAS_PREV:
        first = PREV + (i // T) * 2048
        prior = tl.where(i % T == 0, first, M + (i - 1) * 2048)
    else:
        prior = M + tl.where(i % T == 0, i, i - 1) * 2048
    past = tl.load(prior + offsets).to(tl.float32)
    g = _gate(tl.load(G + i * 16 + s))[:, None]
    diff = past - current
    value = tl.where(g < 0.5, tl.fma(g, diff, current), tl.fma(g - 1.0, diff, past))
    tl.store(OUT + i * 2048 + offsets, value)


@triton.jit
def _read(
    A, DG, SG, STATIC, M, QK, VO, Q, O, K, V, H: tl.constexpr, KV: tl.constexpr, ROWS: tl.constexpr
):
    # Rows are Q, bypass, optional shared K and V. Tensor cores require at least
    # 16 rows even for the 2-row bridge. Padded rows never reach global memory.
    n: tl.constexpr = 2 * (H + KV)
    i = tl.program_id(0)
    r = tl.arange(0, ROWS)
    s = tl.arange(0, 16)
    d = tl.arange(0, 128)
    row = i * n + r
    a = tl.load(A + row[:, None] * 16 + s[None, :], r[:, None] < n, 0).to(tl.float32)
    b = tl.load(STATIC + r[:, None] * 16 + s[None, :], r[:, None] < n, 0)
    dg = _gate(tl.load(DG + row, r < n, 0))
    sg = _gate(tl.load(SG + row, r < n, 0))
    dyn = _bf(a * _bf(0.1 * dg)[:, None])
    fixed = _bf(_bf(b) * _bf(sg * (1.0 / 0.9))[:, None])
    address = (dyn + fixed).to(tl.bfloat16)
    mem = tl.load(M + i * 2048 + s[:, None] * 128 + d[None, :])
    values = _bf(tl.dot(address, mem))
    scale = tl.where((r < H) | (r == 2 * H), tl.load(QK), tl.load(VO))
    # PyTorch promotes a zero-dimensional scale to the tensor dtype here.
    out = values * _bf(scale)[:, None]
    if H:
        off = (i * H + r[:, None]) * 128 + d[None, :]
        tl.store(Q + off, out, r[:, None] < H)
        tl.store(O + off - H * 128, out, (r[:, None] >= H) & (r[:, None] < 2 * H))
    if KV:
        off_kv = i * 128 + d[None, :] + 0 * r[:, None]
        tl.store(K + off_kv, out, r[:, None] == 2 * H)
        tl.store(V + off_kv, out, r[:, None] == 2 * H + 1)


@triton.jit
def _write(A, G, CONTENT, PRIOR, ATTN, OUT, ADD: tl.constexpr):
    i = tl.program_id(0)
    h = tl.arange(0, 16)
    s = tl.arange(0, 16)
    d = tl.arange(0, 128)
    row = i * 8 + h
    keys = tl.load(A + row[None, :] * 16 + s[:, None], h[None, :] < 8, 0)
    g = _gate(tl.load(G + row, h < 8, 0))
    x = tl.load(CONTENT + row[:, None] * 128 + d[None, :], h[:, None] < 8, 0)
    gated = (x.to(tl.float32) * g[:, None]).to(tl.bfloat16)
    out = tl.dot(keys, gated)
    offset = i * 2048 + s[:, None] * 128 + d[None, :]
    if ADD:
        a = tl.load(ATTN + offset).to(tl.float32)
        m = tl.load(PRIOR + offset).to(tl.float32)
        out = m + _bf(a + _bf(out))
    tl.store(OUT + offset, out)


@triton.jit
def _bypass(X, G, BYPASS, OUT):
    off = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + off).to(tl.float32)
    z = _gate(tl.load(G + off))
    tl.store(OUT + off, _bf(x * z) + tl.load(BYPASS + off).to(tl.float32))


def _logits(gate, x):
    return F.linear(x, gate.weight, gate.bias)


def _addresses(port, x):
    raw = port.up(F.gelu(port.down(x), approximate="tanh"))
    return unit(raw.unflatten(-1, (-1, 16)), 1, getattr(port, "eps", 1e-4))


def shift(port, x, memory, previous):
    b, t = x.shape[:2]
    out = torch.empty_like(memory)
    _shift[(b * t,)](
        memory, previous, _logits(port.gate, x), out, t, previous is not None, num_warps=4
    )
    return unit(out, 2, port.eps)


def read(port, x, memory):
    b, t = x.shape[:2]
    q = memory.new_empty((b, t, port.heads, 128))
    bypass = torch.empty_like(q)
    pair = (memory.new_empty((b, t, 128)), memory.new_empty((b, t, 128))) if port.kv else None
    _read[(b * t,)](
        _addresses(port, x),
        _logits(port.dynamic_gate, x),
        _logits(port.static_gate, x),
        port.static,
        memory,
        port.qk_scale,
        port.vo_scale,
        q,
        bypass,
        *(pair or (None, None)),
        port.heads,
        port.kv,
        32 if port.count > 16 else 16,
        num_warps=2,
        enable_fp_fusion=False,
    )
    return q, bypass, pair


def write(port, x, content, memory=None, attn=None):
    b, t = x.shape[:2]
    address_input = unit(x, 1, port.eps) if port.normalize_address_input else x
    out = content.new_empty((b, t, 16, 128))
    _write[(b * t,)](
        _addresses(port, address_input),
        _logits(port.gate, x),
        content,
        memory,
        attn,
        out,
        memory is not None,
        num_warps=2,
        enable_fp_fusion=False,
    )
    return out


def bypass(heads, gate, residual):
    heads = heads.contiguous()
    out = torch.empty_like(heads)
    _bypass[(heads.numel() // 1024,)](
        heads, gate, residual, out, num_warps=4, enable_fp_fusion=False
    )
    return out
