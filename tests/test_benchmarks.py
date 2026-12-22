"""Small offline fixtures for benchmark staging and evidence checks."""

import json
from types import SimpleNamespace

import pytest

from scripts import prepare_benchmarks as prep


def test_download_preconditions_and_counts(tmp_path, monkeypatch):
    name = "gsm8k-test.jsonl"
    path = tmp_path / name
    with pytest.raises(ValueError, match="Missing or corrupt"):
        prep.fetch(tmp_path, name, True)
    path.write_text('{"question": "x"}\n')
    with pytest.raises(ValueError, match="corrupt"):
        prep.fetch(tmp_path, name, True)
    monkeypatch.setitem(prep.SOURCES[name], "sha256", prep.sha256(path))
    with pytest.raises(ValueError, match="count"):
        prep.fetch(tmp_path, name, True)


def test_reference_is_present_and_budget_includes_prefix(tmp_path):
    path = tmp_path / "test.jsonl"
    row = {"index": 0, "input": "42", "answer_prefix": "?", "outputs": ["42"], "length": 5}
    path.write_text(json.dumps(row) + "\n")
    tokenizer = SimpleNamespace(encode=lambda x, **kw: SimpleNamespace(ids=list(x)))
    args = (tokenizer, "niah_single_1")
    assert prep.check_rows(path, 1, 5, 2, *args)["input_tokens"] == 3
    with pytest.raises(ValueError, match="Invalid row"):
        prep.check_rows(path, 1, 4, 2, *args)
    row["outputs"] = ["43"]
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="evidence"):
        prep.check_rows(path, 1, 5, 2, *args)


def test_niah_word_order_including_hyphenated_collisions():
    from scripts.ruler_words import Words

    adjs = ["blue", "blue-eyed", "blue", "blueberry", "a", "blue-eyed-old"]
    nouns = ["eyed-dog", "cat", "dog", "cat", "old-cat"]
    words = Words(adjs, nouns)
    assert list(words) == sorted({a + "-" + n for a in adjs for n in nouns})
