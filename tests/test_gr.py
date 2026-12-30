"""Check the residual-only ablation, its backward pass and cached inference."""

from dataclasses import asdict
from importlib import import_module

import pytest

torch = pytest.importorskip("torch")

from evaluation.adapters import ADAPTERS
from HySparse2 import HySparse2Config, HySparse2ForCausalLM
from HySparse2.mhc import HyperConnection
from HySparse2.optim import build_optimizers
from scripts.architectures import ARCHITECTURES

Config, Model = ARCHITECTURES["hysparse2-gr"]
GR = import_module("HySparse2-GR.model").GatedResidual


def test_gr_size_and_initialization():
    with torch.device("meta"):
        model = Model(Config())
    assert sum(p.numel() for p in model.parameters()) == 305_396_896
    assert sum(isinstance(m, GR) for m in model.modules()) == 47
    assert not any(isinstance(m, HyperConnection) for m in model.modules())
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.model.stream_readout.write is None
    with pytest.raises(ValueError):
        Config(residual_mode="mhc_identity")
    with pytest.raises(ValueError):
        Config(gr_rank=0)

    torch.manual_seed(42)
    base = HySparse2ForCausalLM(HySparse2Config.tiny(vocab_size=67))
    torch.manual_seed(42)
    model = Model(Config.tiny(vocab_size=67))
    common = {k: v for k, v in base.named_parameters() if "_residual." not in k}
    for name, param in common.items():
        assert torch.equal(param, model.get_parameter(name))
    muon, adamw = build_optimizers(model)
    assert model.model.self_decoder[0].q_proj.weight in set(muon.param_groups[0]["params"])
    gates = {p for k, p in model.named_parameters() if k not in common}
    assert gates and gates <= set(adamw.param_groups[0]["params"])


def test_gr_read_write_and_recomputed_backward():
    cfg = Config.tiny()
    gr = GR(cfg)
    x = torch.randn(2, 7, 4, 128, requires_grad=True)
    update = torch.randn_like(x[:, :, 0])
    z = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg.norm_eps)
    flat = z.flatten(-2)
    h = flat @ gr.down.T / 4
    read = ((h * h.sigmoid()) @ gr.up.T).sigmoid().reshape_as(x)
    write = 2 * (flat @ gr.write.T / 4).sigmoid()
    expected = (z * read).mean(-2), x + write.unsqueeze(-1) * update.unsqueeze(-2)
    branch, state = gr(x)
    actual = branch, state.add(update)
    torch.testing.assert_close(actual, expected)

    def gradients(outputs):
        return torch.autograd.grad(sum(t.square().sum() for t in outputs), (x, *gr.parameters()))

    torch.testing.assert_close(gradients(actual), gradients(expected), atol=2e-5, rtol=1e-4)


def test_gr_checkpoint_and_cached_inference(tmp_path):
    cfg = Config.tiny(vocab_size=67)
    model = Model(cfg)
    ids = torch.randint(67, (2, 51))
    result = model(ids, labels=ids)
    result.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    config = {
        "architecture": "hysparse2-gr",
        "manifest_sha256": "test",
        "model": asdict(cfg),
        "layout": {"seq_len": 64, "batch_size": 2, "world_size": 1},
        "eval_batches": 1,
    }
    path = tmp_path / "latest.pt"
    torch.save({"step": 1, "config": config, "model": model.state_dict()}, path)
    adapter = ADAPTERS["hysparse2-gr"](path, torch.device("cpu"))
    with torch.inference_mode():
        prefix = adapter.prefill(ids[:, :50])
        logits, cache = adapter.decode(ids[:, 50:], prefix)
        assert cache.length == 51
        torch.testing.assert_close(logits, result.logits[:, -1], atol=2e-5, rtol=1e-5)
