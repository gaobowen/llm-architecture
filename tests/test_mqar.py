"""Check evidence positions, hit counts, actual anchor probes and distributed coverage."""

import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from evaluation.adapters.hysparse2 import HySparse2Adapter
from evaluation.mqar import MQAR
from HySparse2 import HySparse2Config, HySparse2ForCausalLM
from scripts import evaluate_mqar, prepare_data


@pytest.fixture
def checkpoint(tmp_path):
    cfg = replace(
        HySparse2Config.tiny(vocab_size=512),
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        head_dim=16,
        sparse_layers_per_block=1,
        query_chunk_size=16,
        key_chunk_size=17,
    )
    torch.manual_seed(77)
    model = HySparse2ForCausalLM(cfg)
    config = {
        "model": asdict(cfg),
        "layout": {"seq_len": 64, "batch_size": 2, "world_size": 1},
        "manifest_sha256": "unused",
        "eval_batches": 1,
    }
    path = tmp_path / "model.pt"
    torch.save({"model": model.state_dict(), "config": config, "step": 123}, path)
    return path


def test_no_leakage_and_paired_samples():
    task = MQAR(2048, 64, 42, 49152, 128, 1024)
    tokens, positions = task.example(11)
    longer, same_positions = replace(task, length=8192).example(11)
    assert np.array_equal(tokens[:128], longer[:128])
    assert np.array_equal(tokens[-128:], longer[-128:])
    assert np.array_equal(positions, same_positions)
    assert np.array_equal(tokens[task.queries], tokens[positions - 1])
    assert np.array_equal(np.sort(positions), np.arange(1, 128, 2))
    assert np.all(task.queries - positions >= task.window)
    assert np.unique(tokens[:128]).size == 128
    for x in positions:
        assert (tokens == tokens[x]).sum() == 1
        assert (tokens == tokens[x - 1]).sum() == 2
    with pytest.raises(ValueError, match="outside"):
        replace(task, length=382)
    with pytest.raises(ValueError, match="more distant"):
        replace(task, length=1279)
    with pytest.raises(ValueError, match="distinct key"):
        replace(task, vocab_size=384)


def test_exact_positions_controls_and_task_accuracy():
    task = MQAR(16, 2, 42, 16, 4, 2, first_token=1)
    tokens = torch.tensor([[1, 2, 3, 4] + [5] * 8 + [1, 5, 3, 5]])
    pos = torch.tensor([[1, 3]])
    logits = torch.zeros(1, 2, 16)
    logits[0, 0, 2], logits[0, 1, 4], logits[0, 1, 12] = 1, 1, 2
    ids = torch.tensor([[[[0, 1], [1, 3]]], [[[2, 3], [2, 10]]]])
    rows = task.score(tokens, pos, logits, ids)
    metrics = task.summarize(rows, 2)
    first, second = metrics["anchors"]
    assert first["counts"] == {"key": 1, "value": 2, "pair": 1, "other": 1}
    assert second["counts"] == {"key": 1, "value": 0, "pair": 0, "other": 1}
    assert metrics["mean_value_rate"] == metrics["mean_other_value_rate"] == 0.5
    assert metrics["any_value_rate"] == metrics["candidate_accuracy"] == 1.0
    assert metrics["all_value_rate"] == metrics["paired_difference"] == 0.0
    assert metrics["accuracy"] == 0.5
    assert metrics["uniform_rate"] == pytest.approx((2 / 9 + 2 / 11) / 2)
    for invalid in [-1, 2, 11, 15]:
        corrupt = ids.clone()
        corrupt[1, 0, 1, 1] = invalid
        with pytest.raises(ValueError, match="Top-K index"):
            task.score(tokens, pos, logits, corrupt)


@pytest.mark.parametrize("cached", [False, True])
def test_probe_matches_full_forward_and_sparse_layer_inputs(checkpoint, cached):
    adapter = HySparse2Adapter(checkpoint, torch.device("cpu"))
    task = MQAR(64, 4, 42, 512, 8, 16)
    tokens, _ = task.batch([1, 8], "cpu")
    actual, ids = adapter.mqar(tokens, task.suffix, cached=cached)
    seen = []
    for block in adapter.model.model.cross_decoder:
        assert not block.anchor._forward_hooks
        block.sparse_layers[0].register_forward_pre_hook(
            lambda layer, args: seen.append(args[2][:, task.queries, task.window :])
        )
    with torch.inference_mode():
        expected = adapter(tokens)[:, task.queries]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert torch.equal(ids.sort().values, torch.stack(seen).sort().values)


def test_distributed_matches_single_with_uneven_shards(tmp_path, checkpoint):
    args = [
        "--device",
        "cpu",
        "--checkpoint",
        str(checkpoint),
        "--pairs",
        "4",
        "--sequences",
        "5",
        "--batch-size",
        "2",
        "--lengths",
        "64",
        "96",
    ]
    single = tmp_path / "single"
    distributed = tmp_path / "distributed"
    evaluate_mqar.main([*args, "--output-dir", str(single)])
    with pytest.raises(FileExistsError):
        evaluate_mqar.main([*args, "--output-dir", str(single)])
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(Path(evaluate_mqar.__file__)),
            *args,
            "--output-dir",
            str(distributed),
        ],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        timeout=100,
    )
    result = json.loads((distributed / "results.json").read_text())
    assert result["config"]["checkpoint_step"] == 123
    assert result["config"]["forward_mode"] == "full"
    assert result["config"]["world_size"] == 2
    for length, r in zip([64, 96], result["results"], strict=True):
        filename = f"sequences-{length}.jsonl"
        assert r["sequences_per_rank"] == [3, 2]
        assert r["queries"] == 20
        assert prepare_data.sha256(distributed / filename) == r["sequences_sha256"]
        assert (distributed / filename).read_bytes() == (single / filename).read_bytes()
