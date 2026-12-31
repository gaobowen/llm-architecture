"""Integral GDN on Qwen3.8-mHC. The CUDA checks require the pinned upstream ops."""

import math
from dataclasses import asdict
from importlib import import_module

import pytest

torch = pytest.importorskip("torch")

from evaluation.adapters import ADAPTERS, HYSPARSE_ADAPTERS
from HySparse2.optim import build_optimizers
from scripts.architectures import ARCHITECTURES

ARCH = "qwen3.8-integral-mhc"
Config, Model = ARCHITECTURES[ARCH]
BaseConfig, BaseModel = ARCHITECTURES["qwen3.8-mhc"]
impl = import_module("Qwen3_8-mHC.integral")


def test_gates_and_shared_initialization():
    with torch.device("meta"):
        large = Model(Config())
    assert sum(p.numel() for p in large.parameters()) == 313_768_262
    assert sum(isinstance(m, impl.IntegralReadout) for m in large.modules()) == 15
    torch.manual_seed(42)
    base = BaseModel(BaseConfig.tiny(vocab_size=51))
    torch.manual_seed(42)
    model = Model(Config.tiny(vocab_size=51))
    shared = {k: v for k, v in model.state_dict().items() if ".integration." not in k}
    torch.testing.assert_close(shared, base.state_dict(), rtol=0, atol=0)
    mod = model.model.layers[0].attn.integration
    gamma, lam = mod.gates(torch.randn(2, 7, 64))
    assert gamma.shape == lam.shape == (2, 7, 3, 16)
    torch.testing.assert_close(lam, torch.full_like(lam, -math.expm1(-1 / 1024)))
    torch.testing.assert_close(gamma, 1 - lam)
    muon, adam = build_optimizers(model)
    tokens = torch.randint(51, (2, 13))
    for step in range(2):
        model.zero_grad()
        model(tokens, labels=tokens).loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        for gate in (mod.gamma, mod.lam):
            assert gate.up.weight in set(muon.param_groups[0]["params"])
            assert gate.bias in set(adam.param_groups[0]["params"])
            assert gate.up.weight.grad.norm() > 0
            if step:
                assert gate.down.weight.grad.norm() > 0
        muon.step()
        adam.step()


def test_slow_read_preserves_overwritten_association():
    q = k = torch.ones(1, 2, 1, 1)
    v = torch.tensor([2.0, 8.0]).view_as(q)
    g = torch.zeros(1, 2, 1)
    beta = torch.ones_like(g)
    gamma = torch.tensor([1.0, 0.0]).view_as(q)
    lam = gamma.clone()  # Archive the first write, then freeze the slow state.
    args = q, k, v, g, beta
    reads, (fast, slow) = impl.recurrent_delta(*args, gates=(gamma, lam))
    torch.testing.assert_close(reads.flatten(), torch.tensor([2.0, 2.0]))
    assert fast.item() == pytest.approx(8, abs=1e-5)
    assert slow.item() == pytest.approx(2, abs=1e-5)
    base, state = impl.recurrent_delta(*args)
    for gates in ((torch.ones_like(q), lam), (gamma, torch.ones_like(q))):
        out, (active, _) = impl.recurrent_delta(*args, gates=gates)
        torch.testing.assert_close(out, base)
        torch.testing.assert_close(active, state)


@torch.inference_mode()
def test_integral_checkpoint_and_cache(tmp_path):
    torch.manual_seed(15)
    cfg = Config.tiny(vocab_size=59)
    model = Model(cfg).eval()
    for m in model.modules():
        if isinstance(m, impl.ChannelGate):
            m.bias.zero_()
            m.up.weight.normal_(std=0.1)
    config = {
        "architecture": ARCH,
        "model": asdict(cfg),
        "manifest_sha256": "test",
        "layout": {"seq_len": 64, "batch_size": 2, "world_size": 1},
        "eval_batches": 1,
    }
    path = tmp_path / "model.pt"
    torch.save({"config": config, "model": model.state_dict(), "step": 1}, path)
    assert ARCH not in HYSPARSE_ADAPTERS
    adapter = ADAPTERS[ARCH](path, torch.device("cpu"))
    tokens = torch.randint(59, (2, 33))
    ref = model(tokens).logits
    cache = adapter.prefill(tokens[:, :17])
    assert [s.shape for s in cache.layers[0][1]] == [(2, 3, 16, 16)] * 2
    part = adapter.model(tokens[:, 17:-1], cache=cache, use_cache=True)
    torch.testing.assert_close(part.logits, ref[:, 17:-1], atol=1e-5, rtol=1e-5)
    last, cache = adapter.decode(tokens[:, -1:], part.cache)
    assert cache.length == tokens.size(1)
    torch.testing.assert_close(last, ref[:, -1], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Integral differential test")
@pytest.mark.parametrize("carry", [False, True])
def test_triton_against_reference(carry):
    pytest.importorskip("integral_deltanet")
    torch.manual_seed(23)
    length = 73 if carry else 80
    q, k, v = [
        torch.randn(1, length, h, 128, device="cuda", dtype=torch.bfloat16) for h in (3, 3, 9)
    ]
    g = -torch.rand(1, length, 9, device="cuda") * (0.25 if carry else 20)
    beta = torch.rand_like(g).bfloat16()
    gamma, lam = [torch.rand_like(v, dtype=torch.float32) for _ in range(2)]
    initial = None
    if carry:
        initial = tuple(torch.randn(1, 9, 128, 128, device="cuda") * 0.01 for _ in range(2))
    else:
        gamma.fill_(math.exp(-1 / 1024))
        lam.fill_(-math.expm1(-1 / 1024))
    inputs = tuple(t.requires_grad_() for t in (q, k, v, g, beta, gamma, lam))
    ref, states = impl.recurrent_delta(*inputs[:5], initial, gates=inputs[5:])
    out, final = impl.chunk_integral(*inputs, initial, True)
    upstream = torch.randn_like(ref)
    grads = torch.autograd.grad(out, inputs, grad_outputs=upstream)
    expected = torch.autograd.grad(ref, inputs, grad_outputs=upstream)
    names = ("output", "fast", "slow", "dq", "dk", "dv", "dg", "dbeta", "dgamma", "dlambda")
    for name, a, b in zip(names, (out, *final, *grads), (ref, *states, *expected), strict=True):
        err = (a.float() - b.float()).norm() / b.float().norm()
        print(f"carry={carry} {name} relative L2={err.item():.6g}")
        assert err.item() < 0.035, (name, err)


@torch.no_grad()
def test_readout_probe_disables_only_slow_read():
    probe = import_module("Qwen3_8-mHC.probe_integral").readout_probe
    cfg = Config.tiny(vocab_size=59)
    model = Model(cfg).eval()
    tokens = torch.randint(59, (2, 13))
    base = BaseModel(BaseConfig.tiny(vocab_size=59)).eval()
    base.load_state_dict({k: v for k, v in model.state_dict().items() if ".integration." not in k})
    for m in model.modules():
        if isinstance(m, impl.ChannelGate):
            m.bias.zero_()
    outputs = []

    def evaluate():
        outputs.append(model(tokens).logits)
        return outputs[-1].mean().item()

    result = probe(model, evaluate)
    assert len(result["gate_means"]) == 3
    assert all(r["slow_read"] == r["integration_rate"] == 0.5 for r in result["gate_means"])
    torch.testing.assert_close(outputs[0], model(tokens).logits)
    torch.testing.assert_close(outputs[1], base(tokens).logits)
    assert not torch.allclose(*outputs)


def test_comparison_checks_model_and_training_protocol(tmp_path):
    import json

    compare = import_module("Qwen3_8-mHC.compare_integral").compare
    paths = [tmp_path / arch for arch in ("qwen3.8-mhc", ARCH)]
    for path in paths:
        path.mkdir()
        config = {
            "architecture": path.name,
            "model": asdict(ARCHITECTURES[path.name][0]()),
            "manifest_sha256": "dataset",
            "layout": {"world_size": 1},
            "tokens_per_step": 64,
            "eval_batches": 1,
            "seed": 42,
            "precision": "bf16",
            "device": "cuda",
            "wsd": {"warmup_steps": 0},
            "muon": {},
            "adamw": {},
            "grad_clip": 1.0,
        }
        (path / "config.json").write_text(json.dumps(config))
        event = {
            "event": "train",
            "step": 1,
            "lr": 0.001,
            "tokens": 64,
            "loss": 3.0,
            "grad_norm": 0.5,
            "tokens_per_second": 50,
            "max_peak_bytes": 4,
            "peak_bytes_per_rank": [4],
        }
        (path / "metrics.jsonl").write_text(json.dumps(event) + "\n")
    summary, rows = compare(*paths, steps=1)
    assert summary["tokens"] == 64 and rows[0]["integral_loss"] == 3
    kda = tmp_path / "qwen3.8-kda-mhc"
    kda.mkdir()
    kcfg = {**config, "model": asdict(ARCHITECTURES[kda.name][0]()), "architecture": kda.name}
    (kda / "config.json").write_text(json.dumps(kcfg))
    (kda / "metrics.jsonl").write_bytes((paths[0] / "metrics.jsonl").read_bytes())
    _, rows = compare(*paths, steps=1, kda=kda)
    assert rows[0]["kda_loss"] == 3
    kcfg["model"]["intermediate_size"] -= 16
    (kda / "config.json").write_text(json.dumps(kcfg))
    with pytest.raises(ValueError, match="matched 305M"):
        compare(*paths, steps=1, kda=kda)
    for key, value in [("seed", 0), ("model", dict(config["model"], intermediate_size=512))]:
        (paths[1] / "config.json").write_text(json.dumps({**config, key: value}))
        with pytest.raises(ValueError):
            compare(*paths, steps=1)


def test_probe_resegmentation_preserves_targets():
    import numpy as np

    probe = import_module("Qwen3_8-mHC.probe_integral")
    original = probe.BatchLayout(4, 32, 2, 3)
    tokens = np.arange(1024)
    for length in (8, 32, 64, 128):
        layout = probe.resegment(original, length)
        for rank in range(2):
            for i in range(3):
                ref = original.batch(tokens, i, rank, "cpu")
                batch = layout.batch(tokens, i, rank, "cpu")
                for a, b in zip(ref, batch, strict=True):
                    assert torch.equal(a.flatten(), b.flatten())
    with pytest.raises(ValueError):
        probe.resegment(original, 31)
