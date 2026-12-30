"""Loom-specific math, causality, native checkpoints and HySparse2 sharing."""

from dataclasses import asdict, replace
from importlib import import_module

import pytest

torch = pytest.importorskip("torch")

from evaluation.adapters import ADAPTERS
from HySparse2.optim import build_optimizers
from scripts import train
from scripts.architectures import ARCHITECTURES

LoomConfig, LoomForCausalLM = ARCHITECTURES["hysparse2-loom"]
ports = import_module("HySparse2-Loom.ports")


@pytest.fixture()
def model():
    torch.manual_seed(7)
    cfg = replace(
        LoomConfig.tiny(vocab_size=59),
        hidden_size=64,
        head_dim=16,
        rope_dim=8,
        window_size=4,
        top_k=5,
        query_chunk_size=6,
        key_chunk_size=8,
        intermediate_size=112,
        memory_intermediate_size=48,
        last_intermediate_size=160,
    )
    return LoomForCausalLM(cfg)


@torch.no_grad()
def test_embedding_address_normalization_is_local_and_parameter_free(model):
    torch.manual_seed(7)
    normalized = LoomForCausalLM(replace(model.config, embed_address_norm=True))
    torch.testing.assert_close(normalized.state_dict(), model.state_dict(), rtol=0, atol=0)
    port = normalized.model.embed_write
    assert not model.model.embed_write.normalize_address_input
    assert all(
        not m.normalize_address_input
        for m in normalized.modules()
        if isinstance(m, ports.Write) and m is not port
    )
    x = normalized.model.embed_tokens(torch.tensor([[1, 2, 3]]))
    content = normalized.model.embed_proj(x).unflatten(-1, (port.heads, -1))
    port.gate.weight.normal_(std=0.05)  # A zero gate weight would hide input changes.
    projected = port.down(x / (x.square().mean(-1, keepdim=True) + port.eps).sqrt())
    z = port.up(torch.nn.functional.gelu(projected, approximate="tanh"))
    keys = ports.unit(z.unflatten(-1, (port.heads, port.slots)), 1, port.eps)
    expected = keys.transpose(-1, -2) @ (port.gate(x).unsqueeze(-1) * content)
    torch.testing.assert_close(port(x, content), expected)
    assert torch.isfinite(port(torch.zeros_like(x), content)).all()


def test_nominal_budget_and_dimensions():
    with torch.device("meta"):
        cfg = LoomConfig()
        model = LoomForCausalLM(cfg)
    assert sum(p.numel() for p in model.parameters()) == 305_365_630
    assert (cfg.num_layers, cfg.window_size, cfg.top_k, cfg.memory_slots, cfg.port_width) == (
        23,
        128,
        1024,
        16,
        64,
    )
    assert not model.model.cross_decoder[-1].sparse_layers[-1].write
    assert model.lm_head.weight is model.model.embed_tokens.weight
    with pytest.raises(ValueError):
        replace(cfg, residual_mode="mhc")
    with pytest.raises(SystemExit):
        train.parse_args(
            [
                "--architecture",
                "hysparse2-loom",
                "--residual-mode",
                "mhc",
                "--output-dir",
                "run",
                "--data-dir",
                "d",
            ]
        )


def test_shift_read_write_reference(model):
    cfg = model.config
    x = torch.randn(2, 3, cfg.hidden_size)
    m = torch.randn(2, 3, cfg.memory_slots, cfg.head_dim)
    layer = model.model.self_decoder[0]
    mixed = layer.shift(x, m, None)
    expected = (m + m[:, [0, 0, 1]]) / 2
    expected = expected / (expected.square().mean((-2, -1), keepdim=True) + cfg.norm_eps).sqrt()
    torch.testing.assert_close(mixed, expected)
    r = layer.read
    q, bypass, (k, v) = r(x, mixed)
    packed = r.up(torch.nn.functional.gelu(r.down(x), approximate="tanh")).unflatten(
        -1, (r.count, r.slots)
    )
    dyn = packed / (packed.square().mean(-1, keepdim=True) + 1e-4).sqrt()
    values = torch.einsum("btns,btsd->btnd", dyn * 0.005 + r.static, mixed)
    torch.testing.assert_close(torch.cat((q, bypass, k.unsqueeze(-2), v.unsqueeze(-2)), -2), values)
    assert torch.count_nonzero(r.static[:-1]) == 0 and torch.count_nonzero(r.static[-1]) > 0
    w = layer.attn_write
    keys = w.up(torch.nn.functional.gelu(w.down(x), approximate="tanh")).unflatten(
        -1, (w.heads, w.slots)
    )
    keys = keys / (keys.square().mean(-1, keepdim=True) + cfg.norm_eps).sqrt()
    torch.testing.assert_close(w(x, q), torch.einsum("btns,btnd->btsd", keys, q * 0.1))


@torch.no_grad()
def test_causality_prefill_and_shared_indices(model):
    model.eval()
    x = torch.randint(0, 59, (2, 24))
    seen = []
    hooks = [
        layer.register_forward_pre_hook(
            lambda mod, args, kwargs: seen.append((kwargs["kv"], kwargs["indices"])),
            with_kwargs=True,
        )
        for layer in model.model.cross_decoder[0].sparse_layers
    ]
    logits = model(x).logits
    for hook in hooks:
        hook.remove()
    assert len(seen) == 2 and seen[0][0] is seen[1][0] and seen[0][1] is seen[1][1]
    assert seen[0][1].shape == (2, 24, 9) and seen[0][0][0].shape == (2, 24, 16)
    changed = x.clone()
    changed[:, 12:] = (changed[:, 12:] + 3) % 59
    torch.testing.assert_close(logits[:, :12], model(changed).logits[:, :12])
    cache = model.prefill(x[:, :5])
    cache = model.prefill(x[:, 5:13], cache)
    assert len(cache.previous) == model.config.num_layers
    assert all(t.shape == (2, 1, 8, 16) for t in cache.previous)
    assert cache.length == 13 and cache.self_kv[0][0].size(1) == 4
    for lo, hi in ((13, 19), (19, 20), (20, 24)):
        result = model(x[:, lo:hi], cache=cache, use_cache=True)
        torch.testing.assert_close(logits[:, lo:hi], result.logits, atol=2e-5, rtol=2e-5)
        cache = result.cache


@pytest.mark.parametrize("bf16", [True, False])
def test_backward_optimizer(model, bf16):
    x = torch.randint(0, 59, (2, 17))
    muon, adamw = build_optimizers(model)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        result = model(x, labels=x)
    result.loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.model.embed_write.up.weight.grad.norm() > 0
    assert model.model.cross_decoder[0].anchor.bridge.static.grad.norm() > 0
    muon.step()
    adamw.step()
    assert all(p.isfinite().all() for p in model.parameters())


def test_checkpoint_adapter(model, tmp_path):
    file = tmp_path / "model.pt"
    config = {
        "model": asdict(model.config),
        "architecture": "hysparse2-loom",
        "manifest_sha256": "test",
        "layout": {"seq_len": 16, "batch_size": 2, "world_size": 1},
        "eval_batches": 1,
    }
    torch.save({"step": 5, "model": model.state_dict(), "config": config}, file)
    with pytest.raises(ValueError, match="architecture"):
        ADAPTERS["hysparse2"](file, torch.device("cpu"))
    adapter = ADAPTERS["hysparse2-loom"](file, torch.device("cpu"))
    x = torch.randint(0, 59, (1, 23))
    a, idx = adapter.mqar(x, 6, cached=True)
    b, idx2 = adapter.mqar(x, 6, cached=False)
    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    assert torch.equal(idx, idx2)


def test_matched_training_logs_and_resume(tmp_path):
    import json

    compare = import_module("HySparse2-Loom.compare").compare
    base, run = tmp_path / "baseline", tmp_path / "candidate"
    config = dict.fromkeys(
        [
            "layout",
            "eval_batches",
            "seed",
            "precision",
            "device",
            "muon",
            "adamw",
            "grad_clip",
            "git",
        ],
        1,
    )
    config.update(
        tokens_per_step=10,
        wsd={"total_steps": 2},
        model={"hidden_size": 64},
        manifest_sha256="same",
    )
    for out in (base, run):
        out.mkdir()
        if out == run:
            config["architecture"] = "hysparse2-loom"
        (out / "config.json").write_text(json.dumps(config))
        events = [
            {
                "event": "train",
                "step": i,
                "tokens": i * 10,
                "loss": 1.0 / i,
                "grad_norm": i * 2.0,
                "lr": 0.001,
                "tokens_per_second": i * 10,
                "max_peak_bytes": i * 2**30,
            }
            for i in (1, 2)
        ]
        events.append({"event": "validation", "step": 2, "val_loss": 1.0})
        if out == run:
            events.extend(
                [
                    {"event": "resume", "step": 1},
                    dict(events[1], loss=0.25),
                    {"event": "validation", "step": 2, "val_loss": 0.9},
                ]
            )
        (out / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    summary, rows = compare(base, run)
    assert summary["latest_validation"]["val_loss_delta"] == pytest.approx(-0.1)
    assert rows[-1]["loom_loss"] == 0.625
    assert rows[-1]["loom_tokens_s"] == pytest.approx(20 / 1.5)
    assert rows[-1]["loom_peak_gib"] == 2
    (base / "config.json").write_text(json.dumps(config))
    (run / "config.json").write_text(json.dumps(dict(config, loom_embed_bias_clip=1.0)))
    summary, rows = compare(base, run)
    assert summary["baseline_architecture"] == "hysparse2-loom"
    assert summary["baseline_bias_clip"] is None and summary["loom_bias_clip"] == 1.0
    assert rows[-1]["loom_median_grad_norm"] == rows[-1]["baseline_median_grad_norm"] == 3.0
    (run / "config.json").write_text(json.dumps(dict(config, model={"hidden_size": 32})))
    with pytest.raises(ValueError, match="Loom architecture"):
        compare(base, run)
    (run / "config.json").write_text(json.dumps(dict(config, manifest_sha256="other")))
    with pytest.raises(ValueError, match="manifest_sha256"):
        compare(base, run)


@pytest.mark.parametrize(
    "bias_norm,other_norm", [(12.0, 5.0), (12.0, 0.25), (0.125, 5.0), (0.0, 0.0)]
)
def test_loom_independent_bias_clipping(model, bias_norm, other_norm):
    import math

    clip = train.LoomBiasClip(model, 0.5, 1.0)
    bias = model.model.embed_write.up.bias
    assert clip.bias is bias
    assert set(clip.others) == set(model.parameters()) - {bias}
    assert len(set(clip.others)) == len(clip.others)
    bias.grad = torch.zeros_like(bias)
    bias.grad[0] = bias_norm
    weights = [model.model.embed_write.up.weight, model.model.embed_tokens.weight]
    for p, ratio in zip(weights, [0.6, 0.8], strict=True):
        p.grad = torch.zeros_like(p)
        p.grad[0, 0] = ratio * other_norm
    n = clip.clip_()
    s = clip.metrics()
    assert n.item() == pytest.approx(math.hypot(bias_norm, other_norm))
    assert bias.grad.norm().item() == pytest.approx(min(0.5, bias_norm), abs=1e-6)
    for p, ratio in zip(weights, [0.6, 0.8], strict=True):
        assert p.grad.norm().item() == pytest.approx(ratio * min(1.0, other_norm), abs=1e-6)
    actual = math.hypot(*(p.grad.norm().item() for p in [bias, *weights]))
    assert s["post_clip_grad_norm"] == pytest.approx(actual)
    assert s["other_clip_multiplier"] == pytest.approx(min(1.0, 1.0 / (other_norm + 1e-6)))
    assert s["embed_address_bias_clip_multiplier"] == pytest.approx(
        min(1.0, 0.5 / (bias_norm + 1e-6))
    )


@pytest.mark.parametrize("sparse,windows", [(2, 1), (5, 5), (1, 0)])
@pytest.mark.parametrize("bf16", [False, True])
@torch.inference_mode()
def test_prefill_tail_matches_all_cached_tensors(model, sparse, windows, bf16):
    from scripts.benchmark_loom_prefill import cache_tensors

    # Non-divisible window/chunk sizes and a short first chunk of a new prefix.
    cfg = replace(model.config, sparse_layers_per_block=sparse, self_window_layers=windows)
    model = LoomForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 94))
    old = new = None
    start = 0
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        for end in (1, 5, 30, 31, 43, 91):
            block = ids[:, start:end]
            _, old = model.model(block, use_cache=True, cache=old)
            new = model.prefill(block, new)
            assert new.length == old.length == end
            assert len(new.previous) == cfg.num_layers
            for a, b in zip(cache_tensors(old), cache_tensors(new), strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            after = ids[:, end : end + 3]
            torch.testing.assert_close(
                model(after, cache=old).logits, model(after, cache=new).logits, atol=0, rtol=0
            )
            start = end


@torch.inference_mode()
def test_prefill_trims_attention_queries_only(model, monkeypatch):
    impl = import_module("HySparse2-Loom.model")
    sizes = []
    for name in ("selected_attention", "full_attention", "select_indices"):
        original = getattr(impl, name)

        def observe(q, k, *args, fn=original, op=name):
            sizes.append((op, q.size(1), k.size(1)))
            return fn(q, k, *args)

        monkeypatch.setattr(impl, name, observe)
    ids = torch.randint(0, 59, (2, 49))
    model.prefill(ids)
    # Six cross layers, four-token window, six-query tiles. Keep 7 and 13.
    assert sizes == [
        ("selected_attention", 49, 49),
        ("full_attention", 13, 49),
        ("selected_attention", 7, 49),
        ("full_attention", 7, 49),
        ("select_indices", 7, 49),
        ("selected_attention", 7, 49),
        ("selected_attention", 7, 49),
        ("full_attention", 7, 49),
        ("select_indices", 7, 49),
        ("selected_attention", 7, 49),
    ]
    sizes.clear()
    model(ids, use_cache=True)
    assert all(q == k == 49 for _, q, k in sizes)
    assert len(sizes) == model.config.num_layers + model.config.num_cross_blocks


def test_prefill_metrics_use_slowest_rank_and_separate_peaks():
    from scripts.benchmark_loom_prefill import summarize

    def sample(t):
        return {
            "prefill_ms": t,
            "ttft_ms": t + 10,
            "prefill_peak_bytes": t * 2,
            "peak_bytes": t * 3,
        }

    ranks = [{"p0": [sample(1), sample(7)]}, {"p0": [sample(3), sample(2)]}]
    result = summarize(ranks, "p0", length=101, batch=2)
    assert result["tokens_per_second"] == 80_000
    assert result["ttft_ms"] == 15
    assert result["prefill_peak_bytes_per_rank"] == [14, 6]
    assert result["peak_bytes_per_rank"] == [21, 9]
