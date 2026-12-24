"""Independent next-token checks for both rolling PPL and zero-shot choices."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation import choices

torch = pytest.importorskip("torch")

from evaluation import likelihood
from evaluation.adapters import HySparse2Adapter
from evaluation.batching import batches
from HySparse2 import HySparse2Config, HySparse2ForCausalLM


def test_prompt_and_answer_mapping():
    label, pairs = choices.format_question(
        "winogrande",
        {
            "answer": "2",
            "sentence": "A _ is here.",
            "option1": "dog",
            "option2": "cat",
        },
    )
    assert label == 1 and pairs == [("A dog", "is here."), ("A cat", "is here.")]
    label, pairs = choices.format_question(
        "arc_easy",
        {
            "question": "Which?",
            "answerKey": "3",
            "choices": {"label": ["2", "3", "4"], "text": ["a", "b", "c"]},
        },
    )
    assert label == 1 and pairs[1] == ("Question: Which?\nAnswer:", "b")
    assert choices.format_question(
        "hellaswag",
        {
            "activity_label": "Read",
            "ctx_a": "One.",
            "ctx_b": "they",
            "endings": ["go [a]", "stay"],
            "label": "0",
        },
    ) == (0, [("Read: One. They", "go "), ("Read: One. They", "stay")])


def test_joint_encoding_and_length_normalization():
    class Encoder:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return SimpleNamespace(ids=list(text.encode()))

    q = choices.prepare_question(
        Encoder(),
        "piqa",
        0,
        {
            "goal": "X",
            "sol1": "é",
            "sol2": "more",
            "label": 1,
        },
    )
    first = q["choices"][0]
    assert bytes(first["ids"][first["start"] :]) == " é".encode()
    pred = choices.classify(q, [-2.0, -4.0])
    assert pred["chars"] == [1, 4] and pred["tokens"] == [3, 5]
    assert pred["pred"] == 0 and pred["pred_norm"] == 1
    assert choices.summarize("piqa", [pred])["acc_norm"] == 1.0
    assert "acc_norm" not in choices.summarize("winogrande", [pred])
    with pytest.raises(ValueError):
        choices.classify(q, [0.0, math.nan])


@pytest.fixture
def adapter():
    torch.manual_seed(7)
    cfg = replace(
        HySparse2Config.tiny(vocab_size=32),
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        head_dim=16,
        window_size=2,
        top_k=1,
        sparse_layers_per_block=1,
    )
    a = HySparse2Adapter.__new__(HySparse2Adapter)
    a.model = HySparse2ForCausalLM(cfg).eval()
    return a


def compare_oracle(adapter, windows, tmp_path):
    rows = []
    for batch in batches(windows, 4, 32):
        part = likelihood.predict(adapter, batch, torch.device("cpu"), False)
        path = tmp_path / "part"
        path.write_text("".join(json.dumps(row) + "\n" for row in part))
        rows.extend(likelihood.read_part(path, batch))
        for w, row in zip(batch, part, strict=True):
            seq = torch.tensor(w.ids, dtype=torch.long)
            with torch.inference_mode():
                lp = adapter(seq[None, :-1])[0].log_softmax(-1)
            expected = -sum(lp[i - 1, seq[i]].item() for i in range(w.start, len(seq)))
            assert row["nll"] == pytest.approx(expected, abs=2e-5)
    return rows


@pytest.mark.parametrize("length", [3, 6, 8])
def test_book_targets_cache_and_padding(adapter, tmp_path, length):
    books = [{"tokens": 11, "words": 7}, {"tokens": 2, "words": 1}]
    tokens = np.arange(1, 14, dtype="<u2")
    windows = list(likelihood.book_windows(tokens, books, length, 3, 0))
    assert windows[-1].ids.tolist() == [0, 12, 13]
    assert np.concatenate([w.ids[w.start :] for w in windows]).tolist() == tokens.tolist()
    assert [w.inputs for w in windows] == [3, min(6, length), length, length - 1, 2]
    rows = compare_oracle(adapter, windows, tmp_path)
    result = likelihood.score_books(books, rows)
    assert result["tokens"] == 13
    assert result["word_ppl"] == pytest.approx(result["token_ppl"] ** (13 / 8))
    with pytest.raises(ValueError):
        likelihood.score_books(books, rows + rows[:1])
    with pytest.raises(ValueError):
        likelihood.score_books(books, rows[:-1])


def test_padded_choices_only_score_suffix(adapter, tmp_path):
    questions = [
        {
            "index": 0,
            "gold": 1,
            "choices": [
                {"ids": [1, 2, 3, 4, 5, 6, 7, 8], "start": 3, "chars": 7},
                {"ids": [1, 2, 3, 9], "start": 3, "chars": 2},
            ],
        }
    ]
    rows = compare_oracle(adapter, likelihood.choice_windows(questions), tmp_path)
    assert likelihood.score_choices(questions, rows)[0]["tokens"] == [5, 1]
    with pytest.raises(ValueError):
        likelihood.score_choices(questions, rows * 2)


def test_recheck_raw_and_normalized_decisions():
    from scripts.analyze_likelihood import choice_metrics

    options = [{"ids": [1, 2], "start": 1, "chars": n} for n in (1, 3)]
    questions = [{"index": i, "gold": gold, "choices": options} for i, gold in enumerate([0, 1, 1])]
    rows = [choices.classify(q, [-2.0, -3.0]) for q in questions]
    summary = {"task": "piqa", **choices.summarize("piqa", rows)}
    out = choice_metrics(summary, rows, questions)
    assert out["changed"] == 3 and out["raw_wrong_to_correct"] == 2
    assert out["raw_correct_to_wrong"] == 1
    assert out["wilson95_acc"][0] < 1 / 3 < out["wilson95_acc"][1]
    rows[0]["gold"] = 1
    with pytest.raises(ValueError, match="Inconsistent prediction"):
        choice_metrics(summary, rows, questions)


def test_book_recheck_and_paired_resampling():
    from scripts.analyze_likelihood import book_metrics, paired_delta

    books = [{"tokens": 3, "words": 2}, {"tokens": 1, "words": 1}]
    rows = [
        {"key": [0, 0], "tokens": 2, "nll": 2.0},
        {"key": [0, 2], "tokens": 1, "nll": 3.0},
        {"key": [1, 0], "tokens": 1, "nll": 1.0},
    ]
    summary = likelihood.score_books(books, rows)
    nll, metrics = book_metrics(summary, rows, books, 2, 2)
    np.testing.assert_equal(nll, [5.0, 1.0])
    assert metrics == {"tail_books": 1, "tail_tokens": 1, "tail_token_ppl": math.exp(3.0)}
    sample = np.array([[0, 1], [1, 0]])
    out = paired_delta(nll, np.array([6.0, 1.0]), np.array([3, 1]), sample, 2)
    assert out["delta_nats_per_token_ci95"] == [-0.25, -0.25]
    assert out["books_lower_than_2"] == 1 and out["books_higher_than_2"] == 0
    with pytest.raises(ValueError, match="Invalid PG-19 window"):
        book_metrics(summary, rows[::-1], books, 2, 2)


def test_analysis_checksums_and_completeness(tmp_path):
    from scripts.analyze_likelihood import analyze
    from scripts.prepare_data import sha256

    source = tmp_path / "piqa.jsonl"
    q = {
        "index": 0,
        "gold": 0,
        "choices": [{"ids": [1, n], "chars": 1, "start": 1} for n in (2, 3)],
    }
    source.write_text(json.dumps(q))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sha256": {source.name: sha256(source)}, "books": []}))
    task = tmp_path / "piqa"
    task.mkdir()
    pred = task / "predictions.jsonl"
    row = choices.classify(q, [-0.2, -3.0])
    pred.write_text(json.dumps(row))
    config = {"tasks": ["piqa"], "manifest_sha256": sha256(manifest), "stride": 2, "lengths": [4]}
    summary = {
        "task": "piqa",
        "predictions_sha256": sha256(pred),
        **choices.summarize("piqa", [row]),
    }
    result = tmp_path / "results.json"
    result.write_text(json.dumps({"config": config, "results": []}))
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(tmp_path, tmp_path)
    result.write_text(json.dumps({"config": config, "results": [summary]}))
    assert analyze(tmp_path, tmp_path)["choice"]["piqa"]["changed"] == 0
    pred.write_text("")
    with pytest.raises(ValueError, match="Bad prediction"):
        analyze(tmp_path, tmp_path)


def test_run_resume_and_analyze(tmp_path, monkeypatch, adapter):
    from scripts import analyze_likelihood
    from scripts import evaluate_likelihood as runner
    from scripts.prepare_data import TOKENIZER_SHA256, sha256

    data, run = tmp_path / "data", tmp_path / "eval"
    data.mkdir()
    sources = {"piqa": {"count": 1}, "pg19": {"count": 2}}
    monkeypatch.setattr(runner, "SOURCES", sources)
    monkeypatch.setattr(runner, "PG_WORDS", 5)
    q = {
        "index": 0,
        "gold": 1,
        "choices": [{"ids": [1, 2, n], "chars": 1, "start": 2} for n in (3, 4)],
    }
    (data / "piqa.jsonl").write_text(json.dumps(q) + "\n")
    books = [{"id": "1", "tokens": 6, "words": 3}, {"id": "2", "tokens": 3, "words": 2}]
    np.arange(1, 10, dtype="<u2").tofile(data / "pg19.bin")
    meta = {
        "version": 1,
        "sources": sources,
        "books": books,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "sha256": {f.name: sha256(f) for f in data.iterdir()},
    }
    (data / "manifest.json").write_text(json.dumps(meta))
    adapter.step, adapter.seq_len = 1, 4
    monkeypatch.setitem(runner.ADAPTERS, "hysparse2", lambda path, device: adapter)
    monkeypatch.setattr(runner, "git_info", lambda: {"commit": "test", "dirty": False})
    checkpoint = tmp_path / "model"
    checkpoint.write_bytes(b"fixture")
    args = runner.parse_args(
        [
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--data-dir",
            str(data),
            "--output-dir",
            str(run),
            "--checkpoint",
            str(checkpoint),
            "--stride",
            "2",
            "--lengths",
            "4",
            "6",
            "8",
            "--tasks",
            "piqa",
            "pg19",
            "--pg-batch-size",
            "2",
        ]
    )
    runner.evaluate(args, torch.device("cpu"), 0, 1)
    book_csv = tmp_path / "books.csv"
    metrics = analyze_likelihood.analyze(data, run, book_csv)
    assert metrics["pg19"]["pg19-6"]["tail_tokens"] == 0
    assert book_csv.read_text().splitlines()[0] == "book_id,tokens,words,nll_4,nll_6,nll_8"
    assert metrics["pg19"]["pg19-8"]["vs_previous"]["books_lower_than_6"] == 0
    (run / "pg19-6" / "part-00000.jsonl").unlink()
    args.resume = True
    runner.evaluate(args, torch.device("cpu"), 0, 1)
    assert analyze_likelihood.analyze(data, run) == metrics
    output = json.loads((run / "results.json").read_text())["results"]
    assert output[0]["ranks"][0]["reused"] == 2
    assert 0 < output[2]["ranks"][0]["reused"] < output[2]["windows"]
    args.stride = 1
    with pytest.raises(ValueError, match="Resume configuration"):
        runner.evaluate(args, torch.device("cpu"), 0, 1)


def test_offline_preparation_never_downloads_tokenizer(tmp_path, monkeypatch):
    from scripts import prepare_likelihood as prep

    def cached(repo, filename, *, revision, local_files_only):
        assert (repo, filename, revision) == (prep.MODEL, "tokenizer.json", prep.REVISION)
        assert local_files_only
        raise FileNotFoundError("Not in local cache")

    monkeypatch.setattr(prep, "hf_hub_download", cached)
    monkeypatch.setattr(prep, "fetch", lambda raw, name, offline: raw / name)
    with pytest.raises(FileNotFoundError, match="Not in local cache"):
        prep.prepare(tmp_path, None, True)
