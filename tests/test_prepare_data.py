import gzip
import json
import string
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models

from scripts import prepare_data as data


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    # A character-level tokenizer exercises the real Rust encoding path without a download.
    vocab = {c: i for i, c in enumerate(["<|endoftext|>", *string.printable])}
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.add_special_tokens(["<|endoftext|>"])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    monkeypatch.setattr(data, "TOKENIZER_SHA256", data.sha256(path))
    monkeypatch.setattr(data, "VOCAB_SIZE", len(vocab))

    for prefix, folder in (("web", "fineweb-edu/sample/10BT"), ("math", "finemath/finemath-4plus")):
        root = tmp_path / folder
        root.mkdir(parents=True)
        for i in range(2):
            texts = [f"{prefix} {i} row {j}" for j in range(40)]
            pq.write_table(pa.table({"text": [None, "  ", *texts]}), root / f"{i}.parquet")

    code = tmp_path / "codeparrot-clean"
    code.mkdir()
    with gzip.open(code / "0.json.gz", "wt") as f:
        for j in range(80):
            f.write(json.dumps({"content": f"def f{j}():\n    return {j}\n"}) + "\n")
    return ["--data-dir", str(tmp_path), "--tokenizer-json", str(path), "--val-fraction", "0.2"]


def read_split(root: Path, split: str):
    tokens = np.fromfile(root / f"{split}.bin", dtype="<u2")
    offsets = np.fromfile(root / f"{split}.idx", dtype="<u8")
    sources = np.fromfile(root / f"{split}.src", dtype="u1")
    assert len(offsets) == len(sources) + 1
    assert offsets[0] == 0 and offsets[-1] == len(tokens)
    assert np.all(offsets[1:] > offsets[:-1])
    assert np.array_equal(np.flatnonzero(tokens == 0) + 1, offsets[1:])
    return tokens, offsets, sources


def test_end_to_end_and_determinism(corpus, tmp_path):
    args = data.parse_args([*corpus, "--train-tokens", "600", "--batch-size", "7"])
    meta = data.prepare(args)
    output = tmp_path / "processed/smollm2"
    assert meta["skipped_rows"] == {"fineweb": 4, "finemath": 4, "codeparrot": 0}
    tokens, offsets, sources = read_split(output, "train")
    assert len(tokens) == 600
    assert [np.diff(offsets)[sources == i].sum() for i in range(3)] == [450, 60, 90]
    assert meta["train"]["tokens_by_source"] == dict(zip(data.SOURCES, [450, 60, 90]))

    val, index, _ = read_split(output, "val")
    assert len(val) > 0
    tokenizer = data.load_tokenizer(args.tokenizer_json)
    for start, end in pairwise(index):
        original = "".join(tokenizer.id_to_token(int(i)) for i in val[start : end - 1])
        assert data.is_validation(original, args.seed, args.val_fraction)

    # Use an independent cache and different batch size for the second run.
    args.output_dir = tmp_path / "other" / "dataset"
    args.batch_size = 31
    again = data.prepare(args)
    assert again["sha256"] == meta["sha256"]
    assert data.prepare(args) == meta


def test_literal_eos_and_indentation(corpus):
    tokenizer = data.load_tokenizer(data.parse_args(corpus).tokenizer_json)
    text = "    x = '<|endoftext|>'\n"
    ids = tokenizer.encode_batch_fast([text], add_special_tokens=False)[0].ids
    assert data.EOS not in ids
    assert "".join(tokenizer.id_to_token(i) for i in ids) == text


def test_small_preview_and_cached_rebuild(corpus, tmp_path, monkeypatch):
    args = data.parse_args([*corpus, "--max-docs-per-source", "44", "--val-fraction", "0"])
    meta = data.prepare(args)
    assert meta["skipped_rows"]["fineweb"] == 4  # Limit spans two files.
    assert meta["val"]["tokens"] == 0
    available = meta["train"]["available_by_source"]
    maximum = min(available[k] // p for k, p in zip(data.SOURCES, data.PARTS)) * 20
    assert meta["train"]["tokens"] == maximum

    def no_reads(*args):
        pytest.fail("a completed shard was tokenized again")

    monkeypatch.setattr(data, "read_rows", no_reads)
    args.output_dir = tmp_path / "processed" / "smaller"
    args.train_tokens = 200
    assert data.prepare(args)["train"]["tokens"] == 200
    (args.output_dir / "train.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Checksum"):
        data.prepare(args)


def test_bad_input_can_resume(corpus, tmp_path, capsys):
    args = data.parse_args(corpus)
    bad = tmp_path / "codeparrot-clean" / "1.jsonl.gz"
    with gzip.open(bad, "wt") as f:
        f.write('{"wrong": "field"}\n')
    with pytest.raises(ValueError, match=r"1.jsonl.gz:1:"):
        data.prepare(args)
    assert not (tmp_path / "processed/smollm2").exists()
    with gzip.open(bad, "wt") as f:
        f.write('{"content": "print(123)"}\n')
    data.prepare(args)
    assert "Reusing 0.json.gz" in capsys.readouterr().out
    args.seed += 1
    with pytest.raises(ValueError, match="other data"):
        data.prepare(args)


def test_input_and_quota_checks(corpus, tmp_path):
    with pytest.raises(ValueError, match="Maximum without repetition: 100"):
        data.quotas([75, 32, 71], 120)
    with pytest.raises(SystemExit):
        data.parse_args([*corpus, "--train-tokens", "19"])
    args = data.parse_args([*corpus, "--fineweb-dir", str(tmp_path / "none")])
    with pytest.raises(ValueError, match="--fineweb-dir"):
        data.discover(args)
    args.tokenizer_json.write_text("{}")
    with pytest.raises(ValueError, match="does not match"):
        data.load_tokenizer(args.tokenizer_json)
