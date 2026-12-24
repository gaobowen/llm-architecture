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
