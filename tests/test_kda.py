"""KDA geometry, reference recurrence, cached evaluation and gradient checks."""

from dataclasses import asdict
from importlib import import_module

import pytest

torch = pytest.importorskip("torch")

from evaluation.adapters import ADAPTERS, HYSPARSE_ADAPTERS
from HySparse2.optim import build_optimizers
from scripts.architectures import ARCHITECTURES

ARCH = "qwen3.8-kda-mhc"
Config, Model = ARCHITECTURES[ARCH]
BaseConfig, BaseModel = ARCHITECTURES["qwen3.8-mhc"]
impl = import_module("Qwen3_8-mHC.kda")


def test_only_linear_attention_changes():
    with torch.device("meta"):
        large = Model(Config())
    assert sum(p.numel() for p in large.parameters()) == 305_318_207
    assert large.model.embed_tokens.weight is large.lm_head.weight
    assert asdict(Config()) == {**asdict(BaseConfig()), "kda_output_rank": 416}
    for i, layer in enumerate(large.model.layers, 1):
        assert isinstance(layer.attn, impl.KimiDeltaAttention) == (i % 4 != 0)
    torch.manual_seed(42)
    base = BaseModel(BaseConfig.tiny(vocab_size=97))
    torch.manual_seed(42)
    model = Model(Config.tiny(vocab_size=97))
    shared = model.state_dict()
    for name, value in base.state_dict().items():
        if name.endswith((".attn.a.weight", ".attn.z.weight", ".attn.dt_bias")):
            continue
        torch.testing.assert_close(shared[name], value, atol=0, rtol=0)
    x = torch.randint(97, (2, 13))
    model(x, labels=x).loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    kda = model.model.layers[0].attn
    muon, adam = build_optimizers(model)
    for param in (*kda.a.parameters(), *kda.z.parameters(), kda.b.weight):
        assert param.grad.norm() > 0 and param in set(muon.param_groups[0]["params"])
    for param in (kda.log_rate, kda.dt_bias):
        assert param.grad.norm() > 0 and param in set(adam.param_groups[0]["params"])


def test_channel_decay_and_headwise_limit():
    # No write. The two rows of the memory should decay at different rates.
    q = torch.ones(1, 1, 1, 2)
    v = torch.ones(1, 1, 2, 2)
    beta = torch.zeros(1, 1, 2)
    initial = torch.eye(2).expand(1, 2, 2, 2)
    alpha = torch.tensor([[[[0.25, 0.5], [0.75, 0.9]]]])
    raw = torch.logit(1 - alpha)
    y, state = impl.kda_rule(q, q, v, raw, beta, torch.zeros(2), torch.zeros(4), initial, True)
    torch.testing.assert_close(state, initial * alpha[:, 0, :, :, None])
    torch.testing.assert_close(y, alpha / 2)
    q, k = [torch.randn(2, 17, 1, 8) for _ in range(2)]
    v = torch.randn(2, 17, 3, 8)
    beta = torch.rand(2, 17, 3)
    raw = torch.randn_like(beta)
    expected = impl.recurrent_delta(q, k, v, -torch.nn.functional.softplus(raw), beta)
    actual = impl.kda_rule(
        q,
        k,
        v,
        raw.unsqueeze(-1).expand_as(v),
        beta,
        torch.zeros(3),
        torch.zeros(24),
        use_cache=True,
    )
    torch.testing.assert_close(actual, expected)


@torch.inference_mode()
def test_checkpoint_and_cache(tmp_path):
    torch.manual_seed(42)
    cfg = Config.tiny(vocab_size=53)
    model = Model(cfg).eval()
    tokens = torch.randint(53, (2, 41))
    logits = model(tokens).logits
    config = {
        "architecture": ARCH,
        "model": asdict(cfg),
        "manifest_sha256": "test",
        "layout": {"seq_len": 64, "batch_size": 2, "world_size": 1},
        "eval_batches": 1,
    }
    path = tmp_path / "test.pt"
    torch.save({"config": config, "model": model.state_dict(), "step": 1}, path)
    assert ARCH not in HYSPARSE_ADAPTERS
    adapter = ADAPTERS[ARCH](path, torch.device("cpu"))
    cache = adapter.prefill(tokens[:, :11])
    assert cache.layers[0][1].shape == (2, 3, 16, 16)
    part = adapter.model(tokens[:, 11:-1], use_cache=True, cache=cache)
    torch.testing.assert_close(part.logits, logits[:, 11:-1], rtol=1e-5, atol=1e-5)
    last, cache = adapter.decode(tokens[:, -1:], part.cache)
    assert cache.length == 41
    torch.testing.assert_close(last, logits[:, -1], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA KDA vs recurrent")
@pytest.mark.parametrize("carry", [False, True])
def test_kda_gpu(carry):
    pytest.importorskip("fla")
    torch.manual_seed(13)
    length = 73 if carry else 128
    q, k, v, raw = [
        torch.randn(1, length, h, 128, dtype=torch.bfloat16, device="cuda") for h in (3, 3, 9, 9)
    ]
    beta = torch.rand(1, length, 9, dtype=torch.bfloat16, device="cuda")
    log_rate = torch.linspace(0.1, 15, 9, device="cuda").log()
    bias = torch.full((9 * 128,), -3.0 if carry else 1.0, device="cuda")
    initial = torch.randn(1, 9, 128, 128, device="cuda") * 0.01 if carry else None
    inputs = tuple(t.requires_grad_() for t in (q, k, v, raw, beta, log_rate, bias))
    g = -log_rate.exp()[:, None] * torch.nn.functional.softplus(raw.float() + bias.view(9, 128))
    ref, state = impl.recurrent_delta(q, k, v, g, beta, initial)
    actual, final = impl.kda_rule(*inputs, initial, True)
    upstream = torch.randn_like(ref)
    dg = torch.autograd.grad(actual, inputs, grad_outputs=upstream)
    dr = torch.autograd.grad(ref, inputs, grad_outputs=upstream)
    names = ("output", "state", "dq", "dk", "dv", "draw", "dbeta", "dlog_rate", "dbias")
    for name, a, b in zip(names, (actual, final, *dg), (ref, state, *dr), strict=True):
        err = (a.float() - b.float()).norm() / b.float().norm()
        print(f"carry={carry} {name} relative L2={err.item():.6g}")
        assert err < 0.035, (name, err)
