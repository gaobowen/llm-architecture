from dataclasses import replace
from importlib import import_module

import pytest

torch = pytest.importorskip("torch")

from HySparse2.attention import _selected_chunk, window_indices
from HySparse2.optim import build_optimizers
from scripts.architectures import ARCHITECTURES
from scripts.train import LoomBiasClip

diag = import_module("HySparse2-Loom.gradients")


def test_masked_cpu_matches_gather_and_backward():
    torch.manual_seed(2)
    q = torch.randn(2, 7, 3, 8, requires_grad=True)
    k, v = [torch.randn(2, 9, 8, requires_grad=True) for _ in range(2)]
    ids = window_indices(q, 9, 5).clone()
    ids[:, -1, -1] = 0
    sink = torch.randn(3, requires_grad=True)
    ref = _selected_chunk(q, k, v, ids, sink)
    fast = diag.masked_chunk(q, k, v, ids, sink)
    torch.testing.assert_close(ref, fast)
    vec = torch.randn_like(ref)
    params = (q, k, v, sink)
    torch.testing.assert_close(
        torch.autograd.grad(fast, params, vec),
        torch.autograd.grad(ref, params, vec),
        atol=3e-6,
        rtol=1e-5,
    )


def test_full_batch_attribution_and_optimizer_names():
    torch.manual_seed(12)
    cfg, cls = ARCHITECTURES["hysparse2-loom"]
    model = cls(
        replace(
            cfg.tiny(vocab_size=31),
            hidden_size=64,
            head_dim=16,
            rope_dim=8,
            window_size=3,
            top_k=4,
            query_chunk_size=5,
        )
    )
    tokens = torch.randint(0, 31, (3, 17))
    muon, adam = build_optimizers(model)
    diag.batch_loss(model, (tokens[:, :-1], tokens[:, 1:]), False).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    expected = model.model.embed_write.up.bias.grad.norm().item() ** 2
    muon.step()
    adam.step()
    model.zero_grad(set_to_none=True)
    full = diag.batch_loss(model, (tokens[:, :-1], tokens[:, 1:]), False)
    full.backward()
    reference = {n: p.grad.clone() for n, p in model.named_parameters()}
    loss, act = diag.replay(model, tokens, 3, False, 0, 1, True)
    assert loss == pytest.approx(full.item(), rel=1e-5)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, reference[name], atol=1e-4, rtol=2e-4)
    report = diag.decompose(model, {"adamw": adam.state_dict(), "step": 1}, 1.0)
    assert len(report["layers"]) == model.config.num_layers + 2
    for k in ("layers", "groups", "parameters"):
        assert sum(t["fraction"] for t in report[k].values()) == pytest.approx(1.0)
    assert report["parameters"][diag.BIAS]["clipped_ema_energy"] == pytest.approx(
        expected, rel=1e-5
    )
    assert report["parameters"][diag.BIAS]["optimizer"] == "adamw"
    assert report["parameters"]["model.embed_write.up.weight"]["optimizer"] == "muon"
    assert act["model.embed_write.raw"]["grad_l2"] > 0
    assert act["model.embed_write.unit"]["grad_l2"] > 0
    assert act["model.self_decoder.0.memory"]["grad_l2"] > 0
    params = report["parameters"]
    assert report["excluding_address_bias_norm"] ** 2 == pytest.approx(
        sum(v["grad_norm"] ** 2 for k, v in params.items() if k != diag.BIAS)
    )
    state = {"adamw": adam.state_dict(), "step": 1, "config": {"loom_embed_bias_clip": 0.1}}
    split = diag.decompose(model, state, 1.0)
    assert "clip_multiplier" not in split
    clipper = LoomBiasClip(model, 0.1, 1.0)
    norm = clipper.clip_().item()
    stats = import_module("HySparse2-Loom.bias_ablation").gradient_stats(model, norm, 1.0, clipper)
    for key in (
        "embed_address_bias_clip_multiplier",
        "other_clip_multiplier",
        "post_clip_grad_norm",
    ):
        assert stats[key] == pytest.approx(split[key])
    assert stats["other_norm"] == pytest.approx(report["excluding_address_bias_norm"])
    assert stats["bias_grad_norm"] == pytest.approx(params[diag.BIAS]["grad_norm"])
