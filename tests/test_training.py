"""Training invariants and a real CPU restart through the command-line entry point."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="use uv run --extra cpu pytest to test training")

from HySparse2 import HySparse2Config, HySparse2ForCausalLM
from HySparse2.optim import WSD, build_optimizers
from scripts import prepare_data, train
from scripts.training_data import BatchLayout, Corpus


def test_wsd_phase_boundaries():
    schedule = WSD(8, 2, 2, peak_lr=1e-3, min_lr_ratio=0.1)
    assert [schedule.lr_at(i) for i in range(1, 9)] == pytest.approx(
        [5e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 5.5e-4, 1e-4]
    )
    assert WSD(1, 0, 0).lr_at(1) == 1e-3
    assert WSD(2, 1, 1, min_lr_ratio=0).lr_at(2) == 0
    with pytest.raises(ValueError, match="Step"):
        schedule.lr_at(0)
    with pytest.raises(ValueError, match="peak LR"):
        WSD(10, 4, 7)
    with pytest.raises(ValueError, match="min_lr_ratio"):
        WSD(10, 4, 2, min_lr_ratio=1.2)


@pytest.mark.parametrize("tied", [True, False])
def test_optimizer_partition(tied):
    cfg = replace(
        HySparse2Config.tiny(vocab_size=97), tie_word_embeddings=tied, residual_mode="mhc"
    )
    model = HySparse2ForCausalLM(cfg)
    layer = model.model.self_decoder[0]
    layer.out_proj.weight.requires_grad_(False)
    muon, adamw = build_optimizers(model)
    matrices = set(muon.param_groups[0]["params"])
    auxiliary = set(adamw.param_groups[0]["params"])
    assert not matrices & auxiliary
    assert matrices | auxiliary == {p for p in model.parameters() if p.requires_grad}
    assert model.lm_head.weight in auxiliary and model.model.embed_tokens.weight in auxiliary
    assert set(layer.attn_residual.parameters()) <= auxiliary
    assert {layer.sink, layer.ffn_norm.weight, layer.attn_norm.weight} <= auxiliary
    assert {
        layer.q_proj.weight,
        layer.kv_proj.proj.weight,
        layer.gate.weight,
        layer.ffn.gate_up.weight,
        layer.ffn.down.weight,
        model.model.cross_decoder[0].anchor.bridge.proj.weight,
    } <= matrices
    assert muon.defaults["adjust_lr_fn"] == "match_rms_adamw"
    assert muon.defaults["ns_steps"] == 5 and muon.defaults["nesterov"]
    assert muon.defaults["momentum"] == 0.95 and muon.defaults["weight_decay"] == 0.1
    assert adamw.defaults["betas"] == (0.9, 0.95) and adamw.defaults["weight_decay"] == 0


def test_accumulated_gradients_match_unshifted_labels():
    cfg = replace(
        HySparse2Config.tiny(vocab_size=97),
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        head_dim=16,
        sparse_layers_per_block=1,
    )
    model = HySparse2ForCausalLM(cfg)
    opts = build_optimizers(model)
    tokens = np.arange(65, dtype="<u2")
    corpus = Corpus(tokens, tokens, "test")
    # One batch of two sequences with model-side label shifting is the oracle
    # for two accumulated microsteps with pre-shifted next-token targets.
    seq = torch.arange(65).unfold(0, 33, 32)
    ref = model(seq, labels=seq).loss
    ref.backward()
    grad = model.model.embed_tokens.weight.grad.clone()
    projections = [model.model.self_decoder[0].q_proj.weight, model.model.embed_tokens.weight]
    before = [p.detach().clone() for p in projections]
    loss, _ = train.train_step(
        model, opts, 1e-3, 1e6, corpus, BatchLayout(1, 32, 1, 2), 1, torch.device("cpu"), 0, False
    )
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(model.model.embed_tokens.weight.grad, grad, rtol=1e-4, atol=1e-6)
    for p, old in zip(projections, before, strict=True):
        assert not torch.equal(p, old) and torch.isfinite(p).all()


def test_global_batches_cover_targets_once():
    layout = BatchLayout(batch_size=2, seq_len=5, world_size=3, grad_accum=2)
    assert layout.tokens_per_step == 60
    tokens = np.arange(121, dtype="<u2")
    batches = [
        layout.batch(tokens, micro, rank, torch.device("cpu"))
        for micro in range(4)
        for rank in range(3)
    ]
    assert all(x.shape == (2, 5) and x.dtype == torch.long for x, _ in batches)
    inputs, targets = (torch.cat(ts).flatten() for ts in zip(*batches, strict=True))
    assert torch.equal(inputs, torch.arange(120))
    assert torch.equal(targets, torch.arange(1, 121))
    with pytest.raises(ValueError, match="exceeds"):
        layout.batch(tokens, 4, 0, torch.device("cpu"))


@pytest.fixture
def data_dir(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    meta = {
        "recipe": {
            "format_version": prepare_data.FORMAT_VERSION,
            "tokenizer": {"sha256": prepare_data.TOKENIZER_SHA256},
        },
        "vocab_size": prepare_data.VOCAB_SIZE,
        "eos_token_id": prepare_data.EOS,
        "dtype": "<u2",
    }
    for split, count in (("train", 1025), ("val", 129)):
        tokens = np.random.default_rng(count).integers(97, size=count, dtype="<u2")
        tokens.tofile(root / f"{split}.bin")
        meta[split] = {"tokens": count}
    prepare_data.write_manifest(root, meta)
    return root


def test_budget_and_manifest_checks(data_dir):
    layout = BatchLayout(batch_size=1, seq_len=32, world_size=2, grad_accum=2)
    args = train.parse_args(["--data-dir", str(data_dir), "--output-dir", "unused"])
    corpus = Corpus.open(data_dir)
    schedule, batches = train.plan(args, corpus, layout)
    assert schedule.total_steps == 8 and batches == 2
    args.train_tokens = 256
    assert train.plan(args, corpus, layout)[0].total_steps == 2
    args.train_tokens = 257
    with pytest.raises(ValueError, match="multiple of 128"):
        train.plan(args, corpus, layout)
    args.train_tokens = 2048
    with pytest.raises(ValueError, match="supports 8"):
        train.plan(args, corpus, layout)
    (data_dir / "val.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="size"):
        Corpus.open(data_dir)
    manifest = data_dir / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["recipe"]["tokenizer"]["sha256"] = "wrong"
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="tokenizer"):
        Corpus.open(data_dir)


@pytest.mark.parametrize(
    "architecture,normalize,bias_limit",
    [
        ("hysparse2", False, None),
        ("hysparse2-gr", False, None),
        ("qwen3.8-kda-mhc", False, None),
        ("qwen3.8-mhc", False, None),
        ("qwen3.8-integral-mhc", False, None),
        ("hysparse2-hybrid-loom", False, None),
        ("hysparse2-loom", False, None),
        ("hysparse2-loom", True, None),
        ("hysparse2-loom", False, 0.125),
    ],
)
def test_resume_matches_uninterrupted_run(
    data_dir, tmp_path, monkeypatch, architecture, normalize, bias_limit
):
    # Keep the full stack of attention types, but avoid large checkpoints in CI.
    config_cls, _ = train.ARCHITECTURES[architecture]
    cfg = config_cls.tiny(vocab_size=97)
    if hasattr(cfg, "sparse_layers_per_block"):
        cfg = replace(
            cfg,
            rope_dim=8,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            head_dim=16,
            sparse_layers_per_block=1,
        )
    monkeypatch.setattr(config_cls, "tiny", staticmethod(lambda: cfg))
    args = [
        "--architecture",
        architecture,
        "--tiny",
        "--device",
        "cpu",
        "--data-dir",
        str(data_dir),
        "--steps",
        "4",
        "--seq-len",
        "32",
        "--grad-accum",
        "2",
        "--warmup-steps",
        "2",
        "--decay-steps",
        "1",
        "--eval-batches",
        "1",
        "--log-every",
        "1",
    ]
    flag = "--loom-embed-address-norm"
    if normalize:
        args.append(flag)
    elif architecture == "hysparse2":
        with pytest.raises(SystemExit):
            train.parse_args([*args, flag])
        with pytest.raises(SystemExit):
            train.parse_args([*args, "--loom-embed-bias-clip", "1"])
    if bias_limit is not None:
        args.extend(["--loom-embed-bias-clip", str(bias_limit)])
    full, split = tmp_path / "full", tmp_path / "split"
    train.main([*args, "--output-dir", str(full)])
    partial = [*args, "--output-dir", str(split)]
    train.main([*partial, "--stop-after", "2"])
    if architecture == "hysparse2-loom":
        opposite = [s for s in partial if s != flag] if normalize else [*partial, flag]
        with pytest.raises(ValueError, match="configuration"):
            train.main([*opposite, "--resume"])
        with pytest.raises(ValueError, match="configuration"):
            train.main([*partial, "--resume", "--loom-embed-bias-clip", "0.5"])
    with pytest.raises(FileExistsError, match="not empty"):
        train.main(partial)
    with pytest.raises(ValueError, match="configuration"):
        train.main([*partial, "--resume", "--lr", "0.002"])
    train.main([*partial, "--resume", "--stop-after", "3"])
    checkpoint = split / "latest.pt"
    resumed = torch.load(checkpoint, weights_only=True)
    expected = torch.load(full / "latest.pt", weights_only=True)
    assert resumed["config"] == expected["config"]
    if architecture == "hysparse2-loom" and not normalize and bias_limit is None:
        # Older resumed runs serialized an extra default from Optimizer.__setstate__.
        resumed["config"]["muon"]["differentiable"] = True
        torch.save(resumed, checkpoint)
        with pytest.raises(ValueError, match="configuration"):
            train.main([*partial, "--resume"])
        resumed["config"]["muon"]["differentiable"] = False
        torch.save(resumed, checkpoint)
    train.main([*partial, "--resume"])
    records = [json.loads(line) for line in (split / "metrics.jsonl").read_text().splitlines()]
    steps = [r for r in records if r["event"] == "train"]
    assert [r["tokens"] for r in steps] == [64, 128, 192, 256]
    assert [r["lr"] for r in steps] == pytest.approx([5e-4, 1e-3, 1e-3, 1e-4])
    assert [r["step"] for r in records if r["event"] == "resume"] == [2, 3]
    assert [r["step"] for r in records if r["event"] == "validation"] == [2, 3, 4]
    actual = torch.load(checkpoint, weights_only=True)
    assert actual["step"] == 4
    assert actual["config"] == expected["config"]
    assert actual["config"].get("loom_embed_bias_clip") == bias_limit
    if architecture == "hysparse2-loom":
        assert actual["config"]["model"].get("embed_address_norm") is (True if normalize else None)
        for r in steps:
            assert 0 < r["embed_address_bias_fraction"] < 1
            assert r["embed_address_bias_fraction"] == pytest.approx(
                (r["embed_address_bias_grad_norm"] / r["grad_norm"]) ** 2
            )
            if bias_limit is not None:
                assert r["grad_norm"] == pytest.approx(
                    math.hypot(r["embed_address_bias_grad_norm"], r["other_grad_norm"])
                )
                assert r["post_clip_grad_norm"] <= math.hypot(bias_limit, 1.0)
    torch.testing.assert_close(expected["model"], actual["model"], rtol=0, atol=0)
    torch.testing.assert_close(expected["cpu_rng"], actual["cpu_rng"])
    for key in ("muon", "adamw"):
        assert actual[key]["state"]
        assert actual[key]["param_groups"][0]["lr"] == pytest.approx(1e-4)
        assert expected[key]["param_groups"] == actual[key]["param_groups"]
        torch.testing.assert_close(expected[key]["state"], actual[key]["state"], rtol=0, atol=0)


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf"])
def test_invalid_bias_clip(bad):
    with pytest.raises(SystemExit):
        train.parse_args(
            [
                "--architecture",
                "hysparse2-loom",
                "--data-dir",
                "unused",
                "--output-dir",
                "unused",
                "--loom-embed-bias-clip",
                bad,
            ]
        )


def test_loom_zero_bias_ablation_is_isolated(data_dir, tmp_path, monkeypatch):
    from importlib import import_module

    ablation = import_module("HySparse2-Loom.bias_ablation")
    cfg, _ = train.ARCHITECTURES["hysparse2-loom"]
    tiny = replace(
        cfg.tiny(vocab_size=97),
        rope_dim=8,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        head_dim=16,
        sparse_layers_per_block=1,
    )
    monkeypatch.setattr(cfg, "tiny", staticmethod(lambda: tiny))
    run = tmp_path / "run"
    train.main(
        [
            "--architecture",
            "hysparse2-loom",
            "--tiny",
            "--device",
            "cpu",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(run),
            "--steps",
            "4",
            "--stop-after",
            "2",
            "--seq-len",
            "32",
            "--grad-accum",
            "2",
            "--eval-batches",
            "1",
            "--warmup-steps",
            "2",
            "--decay-steps",
            "1",
        ]
    )
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    output = tmp_path / "diagnosis"
    ablation.experiment([run / "latest.pt"], data_dir, output, 2, torch.device("cpu"), 0, 1)
    assert before == {p.name: p.read_bytes() for p in run.iterdir()}
    records = [json.loads(x) for x in (output / "metrics.jsonl").read_text().splitlines()]
    updates = [r for r in records if r["event"] == "train"]
    assert [(r["arm"], r["step"]) for r in updates] == [
        ("control", 3),
        ("control", 4),
        ("zero", 3),
        ("zero", 4),
    ]
    for control, zero in zip(updates[:2], updates[2:], strict=True):
        assert zero["lr"] == control["lr"]
        assert control["bias_grad_norm"] > 0 and control["bias_l2_after_step"] > 0
        assert zero["bias_grad_norm"] == zero["bias_l2_after_step"] == 0
        assert zero["other_norm"] == pytest.approx(zero["grad_norm"], rel=2e-5)
    baseline = json.loads((run / "metrics.jsonl").read_text().splitlines()[-2])
    assert baseline["event"] == "validation"
    assert records[1]["val_loss"] == pytest.approx(baseline["val_loss"])
    with pytest.raises(FileExistsError):
        ablation.experiment([run / "latest.pt"], data_dir, run, 2, torch.device("cpu"), 0, 1)
