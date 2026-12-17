"""CPU correctness tests. Dense attention is used only as a short-sequence oracle."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch", reason="use uv run --extra cpu pytest to test the model")

from HySparse2 import HySparse2Config, HySparse2ForCausalLM
from HySparse2.attention import full_attention, partial_rope, select_indices, selected_attention
from HySparse2.mhc import HyperConnection, sinkhorn


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        yield


@pytest.fixture
def cfg():
    return replace(
        HySparse2Config.tiny(vocab_size=97),
        hidden_size=32,
        intermediate_size=64,
        num_heads=3,
        head_dim=8,
        rope_dim=4,
        top_k=4,
        window_size=3,
        query_chunk_size=5,
        key_chunk_size=3,
    )


def inputs(cfg, queries, length):
    return (
        torch.randn(2, queries, cfg.num_heads, cfg.head_dim, requires_grad=True),
        torch.randn(2, length, cfg.head_dim, requires_grad=True),
        torch.randn(2, length, cfg.head_dim, requires_grad=True),
    )


def dense_scores(q, k):
    pos = torch.arange(k.size(1))
    causal = pos[None, :] <= pos[-q.size(1) :, None]
    logits = torch.einsum("bthd,bsd->bths", q, k) / q.size(-1) ** 0.5
    return logits.masked_fill(~causal[:, None, :], -torch.inf)


@pytest.mark.parametrize(
    ("queries", "length", "top_k"),
    [(1, 1, 4), (4, 4, 4), (19, 19, 4), (11, 23, 4), (1, 22, 4), (12, 12, 0)],
)
def test_selector_matches_dense_head_probabilities(cfg, queries, length, top_k):
    cfg = replace(cfg, top_k=top_k)
    q, k, _ = inputs(cfg, queries, length)
    ids = select_indices(q, k, cfg)
    assert ids.shape == (2, queries, min(length, cfg.window_size + top_k))
    score = dense_scores(q, k).softmax(-1).amax(dim=2)
    for b in range(2):
        for t in range(queries):
            pos = t + length - queries
            left = max(0, pos + 1 - cfg.window_size)
            global_ids = score[b, t, :left].topk(min(left, top_k)).indices.tolist()
            expected = global_ids + list(range(left, pos + 1))
            actual = [i for i in ids[b, t].tolist() if i != -1]
            assert sorted(actual) == sorted(expected)


@pytest.mark.parametrize(("queries", "length", "padding"), [(11, 19, 0), (13, 13, 12)])
def test_attention_and_gradients_match_dense_oracle(cfg, queries, length, padding):
    q, k, v = inputs(cfg, queries, length)
    sink = torch.randn(cfg.num_heads, requires_grad=True)
    ids = select_indices(q, k, cfg)
    if padding:
        # Exercise early causal rows and masked fallback addresses wrapping past K/V.
        ids = torch.nn.functional.pad(ids, (0, padding), value=-1)
    full = full_attention(q, k, v, cfg)
    sparse = selected_attention(q, k, v, ids, sink, cfg)
    scores = dense_scores(q, k)
    ref_full = torch.einsum("bths,bsd->bthd", scores.softmax(-1), v)
    mask = (torch.arange(k.size(1)) == ids[..., None]).any(dim=2)
    masked = scores.masked_fill(~mask[:, :, None, :], -torch.inf)
    with_sink = torch.cat((masked, sink[None, None, :, None].expand(*scores.shape[:-1], 1)), -1)
    ref_sparse = torch.einsum("bths,bsd->bthd", with_sink.softmax(-1)[..., :-1], v)
    torch.testing.assert_close(full, ref_full)
    torch.testing.assert_close(sparse, ref_sparse)
    params = (q, k, v, sink)
    actual = torch.autograd.grad(full.square().sum() + sparse.square().sum(), params)
    expected = torch.autograd.grad(ref_full.square().sum() + ref_sparse.square().sum(), params)
    for value, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, ref, atol=1e-5, rtol=1e-5)


def test_local_rope_keeps_tail_and_absolute_offsets(cfg):
    q, k, _ = inputs(cfg, 9, 9)
    rotated = partial_rope(q, k, 0, cfg)
    suffix = partial_rope(q[:, 5:], k[:, 5:], 5, cfg)
    for original, whole, part in zip((q, k), rotated, suffix, strict=True):
        torch.testing.assert_close(whole[:, 5:], part)
        torch.testing.assert_close(whole[..., cfg.rope_dim :], original[..., cfg.rope_dim :])
        assert not torch.equal(whole[:, 1:, :], original[:, 1:, :])


def test_two_levels_of_kv_sharing(cfg):
    model = HySparse2ForCausalLM(cfg)
    backbone = model.model
    observed = []
    anchor_inputs = []
    shared = []
    backbone.self_decoder[cfg.self_window_layers].attn_norm.register_forward_hook(
        lambda m, args, out: observed.append(out)
    )
    for block in backbone.cross_decoder:
        block.anchor.bridge.register_forward_pre_hook(lambda m, args: anchor_inputs.append(args[0]))
        block.anchor.register_forward_hook(lambda m, args, out: shared.append((args[1], out[1])))
        for layer in block.sparse_layers:
            layer.register_forward_pre_hook(lambda m, args: shared.append((args[1], args[2])))
    model(torch.randint(cfg.vocab_size, (2, 17)))
    assert len(anchor_inputs) == cfg.num_cross_blocks
    assert all(x is observed[0] for x in anchor_inputs)
    stride = 1 + cfg.sparse_layers_per_block
    assert len(shared) == cfg.num_cross_blocks * stride
    assert shared[0][0][0] is not shared[stride][0][0]
    for offset in range(0, len(shared), stride):
        kv, ids = shared[offset]
        assert all(k is kv and i is ids for k, i in shared[offset + 1 : offset + stride])


@pytest.mark.parametrize("mode", ["mhc_identity", "mhc", "standard"])
@torch.no_grad()
def test_causality_prefill_and_incremental_decode(cfg, mode):
    cfg = replace(cfg, residual_mode=mode)
    m = HySparse2ForCausalLM(cfg).eval()
    ids = torch.randint(cfg.vocab_size, (2, 23))
    all_logits = m(ids).logits
    perturbed = ids.clone()
    perturbed[:, 14:] = (perturbed[:, 14:] + 1) % cfg.vocab_size
    torch.testing.assert_close(m(perturbed).logits[:, :14], all_logits[:, :14])
    queries = []
    m.model.cross_decoder[0].anchor.q_proj.register_forward_pre_hook(
        lambda m, args: queries.append(args[0].size(1))
    )
    first = m(ids[:, :14], use_cache=True, last_token_only=True)
    assert queries == [1]
    assert [k.size(1) for k, _ in first.cache.self_kv] == [cfg.window_size, 14, cfg.window_size]
    assert len(first.cache.cross_kv) == cfg.num_cross_blocks
    assert all(k.shape == (2, 14, cfg.head_dim) for k, _ in first.cache.cross_kv)
    torch.testing.assert_close(first.logits, all_logits[:, 13:14])
    one = m(ids[:, 14:15], cache=first.cache, use_cache=True)
    torch.testing.assert_close(one.logits, all_logits[:, 14:15])
    chunk = m(ids[:, 15:], cache=one.cache, use_cache=True)
    assert chunk.cache.length == 23 and first.cache.length == 14
    torch.testing.assert_close(chunk.logits, all_logits[:, 15:])


@pytest.mark.parametrize("mode", ["mhc_identity", "mhc", "standard"])
def test_causal_loss_weight_tying_and_optimizer_step(cfg, mode):
    cfg = replace(cfg, residual_mode=mode)
    m = HySparse2ForCausalLM(cfg)
    assert m.model.embed_tokens.weight is m.lm_head.weight
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(cfg.vocab_size, (2, 19))
    labels = x.clone()
    labels[:, 6] = -100
    out = m(x, labels)
    ref = torch.nn.functional.cross_entropy(out.logits[:, :-1].transpose(1, 2), labels[:, 1:])
    torch.testing.assert_close(out.loss, ref)
    out.loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    bridge = m.model.cross_decoder[0].anchor.bridge.proj.weight
    before = bridge.detach().clone()
    opt.step()
    assert not torch.equal(before, bridge)
    with pytest.raises(ValueError, match="complete sequence"):
        m(x, labels, last_token_only=True)


def test_default_structure():
    cfg = HySparse2Config()
    with torch.device("meta"):
        model = HySparse2ForCausalLM(cfg)
    assert cfg.num_layers == 23
    assert (cfg.residual_mode, cfg.num_streams) == ("mhc_identity", 4)
    assert sum(p.numel() for p in model.parameters()) == 305_380_972
    assert sum(isinstance(m, HyperConnection) for m in model.modules()) == 2 * cfg.num_layers
    assert (cfg.vocab_size, cfg.window_size, cfg.top_k) == (49_152, 128, 1024)
    with pytest.raises(ValueError, match="rope_dim"):
        replace(cfg, rope_dim=63)
    with pytest.raises(ValueError, match="residual_mode"):
        replace(cfg, residual_mode="unknown")
    with pytest.raises(ValueError, match="mhc_streams"):
        replace(cfg, mhc_streams=1)
    with pytest.raises(ValueError, match="sinkhorn_iterations"):
        replace(cfg, sinkhorn_iterations=0)


@torch.no_grad()
def test_cache_only_prefill_skips_cross_blocks_and_can_extend(cfg):
    m = HySparse2ForCausalLM(cfg).eval()
    ids = torch.randint(cfg.vocab_size, (2, 25))
    expected = m(ids).logits[:, -1:]
    calls = []
    for block in m.model.cross_decoder:
        block.register_forward_pre_hook(lambda module, args: calls.append(module))
    prefix = m.prefill(ids[:, :13])
    prefix = m.prefill(ids[:, 13:-1], cache=prefix)
    assert not calls and prefix.length == 24
    decoded = m(ids[:, -1:], cache=prefix, use_cache=True)
    assert len(calls) == cfg.num_cross_blocks and decoded.cache.length == 25
    torch.testing.assert_close(decoded.logits, expected)


@pytest.mark.parametrize("mode", ["mhc_identity", "mhc"])
def test_mixed_precision_forward_and_backward(cfg, mode):
    cfg = replace(cfg, residual_mode=mode)
    m = HySparse2ForCausalLM(cfg)
    ids = torch.randint(cfg.vocab_size, (1, 12))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(ids, labels=ids)
    assert out.logits.dtype == torch.bfloat16
    assert out.loss.dtype == torch.float32
    out.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize("mode", ["mhc_identity", "mhc"])
def test_hyper_connection_matches_per_token_equations(cfg, mode):
    cfg = replace(cfg, residual_mode=mode, mhc_streams=3)
    layer = HyperConnection(cfg)
    n = cfg.num_streams
    x = torch.randn(2, 5, n, cfg.hidden_size, requires_grad=True)
    update = torch.randn(2, 5, cfg.hidden_size)
    with torch.no_grad():
        layer.scale.fill_(0.7)
    branch, state = layer(x)
    result = state.add(update)

    # Independent reference with explicit reductions and positive-domain Sinkhorn.
    flat = x.flatten(-2)
    normed = flat / (flat.square().mean(-1, keepdim=True) + cfg.norm_eps).sqrt()
    raw = normed @ layer.weight.T
    pre = torch.sigmoid(raw[..., :n] * 0.7 + layer.pre_bias)
    post = 2 * torch.sigmoid(raw[..., n : 2 * n] * 0.7 + layer.post_bias)
    torch.testing.assert_close(branch, (pre[..., None] * x).sum(-2))
    if mode == "mhc_identity":
        assert layer.res_bias is None and raw.size(-1) == 2 * n
        assert state.skip is x
        skip = x
    else:
        mix = (raw[..., 2 * n :].reshape(2, 5, n, n) * 0.7 + layer.res_bias).exp()
        for _ in range(cfg.sinkhorn_iterations):
            mix = mix / mix.sum(-2, keepdim=True)
            mix = mix / mix.sum(-1, keepdim=True)
        skip = torch.einsum("btij,btjd->btid", mix, x)
    torch.testing.assert_close(result, skip + post[..., None] * update.unsqueeze(-2))
    (result.square().mean() + branch.square().mean()).backward()
    for param in [x, *layer.parameters()]:
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


def test_sinkhorn_is_doubly_stochastic_and_stable():
    logits = torch.randn(2, 7, 4, 4) + 1000
    matrix = sinkhorn(logits, 20)
    assert torch.isfinite(matrix).all() and (matrix >= 0).all()
    for dim in (-2, -1):
        torch.testing.assert_close(matrix.sum(dim), torch.ones(2, 7, 4))


def test_standard_residual_has_no_gates_or_extra_parameters(cfg):
    layer = HyperConnection(replace(cfg, residual_mode="standard"))
    x = torch.randn(2, 5, cfg.hidden_size)
    update = torch.randn_like(x)
    branch, state = layer(x.unsqueeze(-2))
    assert not list(layer.parameters())
    torch.testing.assert_close(branch, x)
    torch.testing.assert_close(state.add(update).squeeze(-2), x + update)


def test_tied_scores_choose_same_positions_in_batch_and_decode(cfg):
    q, k, _ = inputs(cfg, 22, 22)
    q = torch.zeros_like(q)
    batch_ids = select_indices(q, k, cfg)
    for pos in range(cfg.window_size + cfg.top_k, q.size(1)):
        step_ids = select_indices(q[:, pos : pos + 1], k[:, : pos + 1], cfg)
        assert torch.equal(step_ids[:, 0], batch_ids[:, pos])
        assert step_ids[0, 0, cfg.window_size :].tolist() == list(range(cfg.top_k))
