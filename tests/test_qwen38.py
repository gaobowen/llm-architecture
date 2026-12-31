"""Structure, state continuity and differential checks for dense Qwen3.8 + mHC."""

from dataclasses import asdict
from importlib import import_module

import pytest

torch = pytest.importorskip("torch")

from evaluation.adapters import ADAPTERS, HYSPARSE_ADAPTERS
from HySparse2.mhc import HyperConnection
from HySparse2.optim import build_optimizers
from scripts.architectures import ARCHITECTURES

Config, Model = ARCHITECTURES["qwen3.8-mhc"]
impl = import_module("Qwen3_8-mHC.model")


def test_qwen38_layout():
    with torch.device("meta"):
        model = Model(Config())
    assert sum(p.numel() for p in model.parameters()) == 305_377_862
    assert model.model.embed_tokens.weight is model.lm_head.weight
    layers = model.model.layers
    assert [type(m.attn) for m in layers] == ([impl.GatedDeltaNet] * 3 + [impl.GatedAttention]) * 5
    connections = [m for m in model.modules() if isinstance(m, HyperConnection)]
    assert len(connections) == 40
    assert all(m.n == 4 and m.res_bias is not None and m.iterations == 20 for m in connections)
    for kwargs in ({"num_layers": 7}, {"num_kv_heads": 4}, {"linear_key_heads": 5}):
        with pytest.raises(ValueError):
            Config(**kwargs)


def test_recurrence_decays_then_corrects_and_reads():
    # One key per group, two independent memories. Check an exact two-token update.
    q = k = torch.ones(1, 2, 1, 1)
    v = torch.tensor([[[[2.0], [4.0]], [[7.0], [1.0]]]])
    g = torch.full((1, 2, 2), 0.5).log()
    beta = torch.tensor([[[1.0, 0.5], [0.5, 1.0]]])
    result, state = impl.recurrent_delta(q, k, v, g, beta)
    torch.testing.assert_close(
        result.flatten(), torch.tensor([2.0, 2.0, 4.0, 1.0]), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(state.flatten(), torch.tensor([4.0, 1.0]), atol=1e-5, rtol=1e-5)


def test_qwen38_gradients_and_partition():
    torch.manual_seed(42)
    m = Model(Config.tiny(vocab_size=79))
    x = torch.randint(79, (2, 17))
    m(x, labels=x).loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    gdn = m.model.layers[0].attn
    full = m.model.layers[-1].attn
    mhc = m.model.layers[1].attn_residual
    for p in (mhc.weight, gdn.a.weight, gdn.b.weight, gdn.conv.weight, full.q_gate.weight):
        assert p.grad.abs().sum() > 0
    muon, adam = build_optimizers(m)
    assert {gdn.qkv.weight, full.q_gate.weight, gdn.a.weight} <= set(muon.param_groups[0]["params"])
    assert {mhc.weight, gdn.conv.weight, gdn.log_rate, gdn.dt_bias} <= set(
        adam.param_groups[0]["params"]
    )


@torch.inference_mode()
def test_causal_cache_and_adapter(tmp_path):
    torch.manual_seed(13)
    cfg = Config.tiny(vocab_size=59)
    m = Model(cfg).eval()
    x = torch.randint(59, (2, 23))
    ref = m(x).logits
    changed = x.clone()
    changed[:, 12:] = (changed[:, 12:] + 2) % 59
    torch.testing.assert_close(m(changed).logits[:, :12], ref[:, :12])
    config = {
        "architecture": "qwen3.8-mhc",
        "model": asdict(cfg),
        "manifest_sha256": "test",
        "layout": {"seq_len": 64, "batch_size": 2, "world_size": 1},
        "eval_batches": 1,
    }
    p = tmp_path / "test.pt"
    torch.save({"config": config, "model": m.state_dict(), "step": 1}, p)
    assert "qwen3.8-mhc" not in HYSPARSE_ADAPTERS
    adapter = ADAPTERS["qwen3.8-mhc"](p, torch.device("cpu"))
    cache = adapter.prefill(x[:, :1])
    for start, end in ((1, 3), (3, 16), (16, 22)):
        output = adapter.model(x[:, start:end], use_cache=True, cache=cache)
        torch.testing.assert_close(output.logits, ref[:, start:end], atol=1e-5, rtol=1e-5)
        cache = output.cache
        assert cache.length == end and cache.layers[0][0].shape[-1] == 3
        assert cache.layers[0][1].shape == (2, 3, 16, 16)
        assert cache.layers[-1][0].shape[2] == end
    logits, cache = adapter.decode(x[:, -1:], cache)
    torch.testing.assert_close(logits, ref[:, -1], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FLA differential test")
def test_fla_against_recurrence():
    pytest.importorskip("fla")
    torch.manual_seed(40)
    # Production head geometry, a non-aligned length and a nonzero carry.
    q, k, v = [torch.randn(1, 73, h, 128, device="cuda", dtype=torch.bfloat16) for h in (3, 3, 9)]
    g = -torch.rand(1, 73, 9, device="cuda") * 0.25
    beta = torch.rand_like(g).bfloat16()
    initial = torch.randn(1, 9, 128, 128, device="cuda") * 0.01
    inputs = tuple(t.requires_grad_() for t in (q, k, v, g, beta))
    ref, state = impl.recurrent_delta(*inputs, initial)
    out, final = impl.delta_rule(*inputs, initial, True)
    upstream = torch.randn_like(ref)

    def close(value, expected):
        error = (value.float() - expected.float()).norm() / expected.float().norm()
        assert error.item() < 0.035, error

    close(out, ref)
    close(final, state)
    actual = torch.autograd.grad(out, inputs, grad_outputs=upstream)
    expected = torch.autograd.grad(ref, inputs, grad_outputs=upstream)
    for a, e in zip(actual, expected, strict=True):
        close(a, e)
