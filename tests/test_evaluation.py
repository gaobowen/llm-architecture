"""Check packed next-token scoring against a tiny, independent per-sequence oracle."""

import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from evaluation.perplexity import ValidationSet, accumulate, summarize
from HySparse2 import HySparse2Config, HySparse2ForCausalLM
from scripts import evaluate, prepare_data


@pytest.fixture
def example(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    # Documents cross both sequence and batch boundaries. Token zero is EOS.
    tokens = np.array([2, 3, 0, 4, 5, 6, 7, 1, 2, 0, 8, 0, 1, 2, 3, 4, 5, 0, 9, 0], dtype="<u2")
    tokens.tofile(data / "val.bin")
    np.array([0, 3, 10, 12, 18, 20], dtype="<u8").tofile(data / "val.idx")
    np.array([0, 1, 2, 0, 2], dtype=np.uint8).tofile(data / "val.src")
    meta = {
        "recipe": {"tokenizer": {"sha256": prepare_data.TOKENIZER_SHA256}},
        "dtype": "<u2",
        "eos_token_id": 0,
        "source_ids": {str(i): name for i, name in enumerate(prepare_data.SOURCES)},
        "val": {
            "tokens": len(tokens),
            "tokens_by_source": {"fineweb": 9, "finemath": 7, "codeparrot": 4},
        },
    }
    prepare_data.write_manifest(data, meta)
    digest = prepare_data.sha256(data / "manifest.json")

    cfg = replace(
        HySparse2Config.tiny(vocab_size=16),
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        head_dim=16,
        window_size=2,
        top_k=1,
        sparse_layers_per_block=1,
    )
    torch.manual_seed(5)
    model = HySparse2ForCausalLM(cfg).eval()
    config = {
        "model": asdict(cfg),
        "layout": {"seq_len": 4, "batch_size": 1, "world_size": 1},
        "manifest_sha256": digest,
        "eval_batches": 1,
    }
    torch.save({"model": model.state_dict(), "config": config, "step": 42}, tmp_path / "model.pt")
    return data, digest, tokens, model


def test_targets_use_document_of_next_token(example):
    directory, digest, _, _ = example
    d = ValidationSet.open(directory, digest)
    assert d.target_counts.tolist() == [8, 7, 4]
    assert d.target_sources(0, 19).tolist() == [0] * 2 + [1] * 7 + [2] * 2 + [0] * 6 + [2] * 2
    assert d.target_sources(8, 12).tolist() == [1, 2, 2, 0]


def test_manifest_and_source_integrity(example):
    directory, digest, _, _ = example
    with pytest.raises(ValueError, match="manifest"):
        ValidationSet.open(directory, "wrong")
    src = directory / "val.src"
    src.write_bytes(bytes([0, 1, 2, 0, 9]))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        ValidationSet.open(directory, digest)
    manifest = directory / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["sha256"]["val.src"] = prepare_data.sha256(src)
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="boundaries or source"):
        ValidationSet.open(directory, prepare_data.sha256(manifest))


def test_absent_sources_and_nonfinite_loss():
    stats = np.zeros((4, 2))
    accumulate(stats, np.array([1.0, 3.0]), np.array([0, 0]), 0)
    out = summarize(stats)
    assert out["by_source"]["fineweb"]["ppl"] == pytest.approx(math.exp(2.0))
    assert out["by_source"]["finemath"]["ppl"] is None
    assert out["training_prefix"]["loss"] is None
    with pytest.raises(ValueError, match="Non-finite"):
        accumulate(stats, np.array([np.nan]), np.array([0]), 1)


@pytest.mark.parametrize("world", [1, 2])
def test_full_stream_including_partial_batch(example, tmp_path, world):
    data, _, tokens, model = example
    out = tmp_path / "out"
    # Per-rank batch of 8 targets. In the last round only rank 0 scores 3 targets.
    args = [
        "--device",
        "cpu",
        "--data-dir",
        str(data),
        "--checkpoint",
        str(tmp_path / "model.pt"),
        "--batch-size",
        "2",
        "--output-dir",
        str(out),
        "--log-every",
        "1",
    ]
    if world == 1:
        evaluate.main(args)
        with pytest.raises(FileExistsError):
            evaluate.main(args)
    else:
        script = Path(evaluate.__file__)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                str(script),
                *args,
            ],
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            timeout=100,
        )
    actual = json.loads((out / "results.json").read_text())
    assert actual["tokens_per_rank"] == ([19] if world == 1 else [11, 8])
    assert actual["config"]["checkpoint_step"] == 42
    assert actual["config"]["world_size"] == world

    # No padding, no distributed code, and direct log_softmax rather than cross_entropy.
    with torch.no_grad():
        ids = torch.tensor(tokens, dtype=torch.long)
        scores = []
        for start in range(0, len(ids) - 1, 4):
            seq = ids[start : start + 5]
            logp = model(seq[:-1].unsqueeze(0)).logits[0].log_softmax(-1)
            scores.extend((-logp[torch.arange(len(seq) - 1), seq[1:]]).tolist())
    scores = np.array(scores)
    expected_sources = np.repeat([0, 1, 2, 0, 2], [2, 7, 2, 6, 2])

    def check(group, values):
        assert group["tokens"] == len(values)
        assert group["nll_sum"] == pytest.approx(values.sum(), rel=1e-6)
        assert group["loss"] == pytest.approx(values.mean(), rel=1e-6)
        assert group["ppl"] == pytest.approx(math.exp(values.mean()), rel=1e-6)

    check(actual["overall"], scores)
    check(actual["training_prefix"], scores[:4])
    for i, s in enumerate(prepare_data.SOURCES):
        check(actual["by_source"][s], scores[expected_sources == i])
