"""Structural, gradient and incremental inference checks for the P4 hybrid."""

from dataclasses import replace
from importlib import import_module

import pytest

torch = pytest.importorskip("torch")

from evaluation.adapters import ADAPTERS
from HySparse2.mhc import HyperConnection
from HySparse2.model import SelfLayer, SparseLayer
from HySparse2.optim import build_optimizers
from scripts.architectures import ARCHITECTURES

Config, Model = ARCHITECTURES["hysparse2-hybrid-loom"]
loom = import_module("HySparse2-Loom.model")


def test_hybrid_layout_and_size():
    with torch.device("meta"):
        model = Model(Config())
    assert sum(p.numel() for p in model.parameters()) == 305_369_150
    assert model.lm_head.weight is model.model.embed_tokens.weight
    layers = list(model.model.self_decoder)
    for block in model.model.cross_decoder:
        layers.extend([block.anchor, *block.sparse_layers])
    assert len(layers) == 23
    assert [i for i, layer in enumerate(layers, 1) if isinstance(layer, loom.Layer)] == [6, 12, 18]
    assert [layers[i].write for i in [5, 11, 17]] == [True, True, False]
    assert sum(isinstance(layer, SelfLayer) for layer in layers) == 10
    assert sum(isinstance(layer, SparseLayer) for layer in layers) == 10
    assert sum(isinstance(mod, HyperConnection) for mod in model.modules()) == 40
    with pytest.raises(ValueError):
        Config(residual_mode="standard")


@pytest.fixture
def model():
    torch.manual_seed(42)
    cfg = replace(
        Config.tiny(vocab_size=67),
        window_size=4,
        top_k=5,
        query_chunk_size=7,
        key_chunk_size=8,
        self_window_layers=2,
    )
    return Model(cfg)


def test_hybrid_gradients_and_streams(model):
    x = torch.randint(67, (2, 25))
    out = model(x, labels=x)
    out.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    m = model.model
    for port in (m.memory_write, m.self_decoder[2].attn_write, m.cross_decoder[0].anchor.ffn_write):
        assert port.up.weight.grad.abs().sum() > 0
    assert m.cross_decoder[1].anchor.shift.gate.weight.grad.abs().sum() > 0
    muon, adam = build_optimizers(model)
    assert m.memory_proj.weight in set(muon.param_groups[0]["params"])
    assert m.self_decoder[0].attn_residual.weight in set(adam.param_groups[0]["params"])


@torch.inference_mode()
def test_hybrid_causality_cache_and_mqar(model):
    model.eval()
    cfg = model.config
    x = torch.randint(67, (2, 75))
    logits = model(x).logits
    changed = x.clone()
    changed[:, 32:] = (changed[:, 32:] + 3) % 67
    torch.testing.assert_close(model(changed).logits[:, :32], logits[:, :32])
    prefix = model.prefill(x[:, :12])
    prefix = model.prefill(x[:, 12:65], prefix)
    assert len(prefix.previous) == 3
    assert all(t.shape == (2, 1, cfg.memory_slots, cfg.head_dim) for t in prefix.previous)
    for start, end in [(65, 66), (66, 72), (72, 75)]:
        out = model(x[:, start:end], cache=prefix, use_cache=True)
        torch.testing.assert_close(out.logits, logits[:, start:end], atol=3e-5, rtol=3e-5)
        prefix = out.cache
    adapter = ADAPTERS["hysparse2-hybrid-loom"].__new__(ADAPTERS["hysparse2-hybrid-loom"])
    adapter.model = model
    a, ia = adapter.mqar(x, 10)
    b, ib = adapter.mqar(x, 10, cached=True)
    torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
    assert ia.shape == (2, 2, 5, 5) and torch.equal(ia, ib)
