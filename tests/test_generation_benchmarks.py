"""Offline benchmark checks. Never run generated code in the test process."""

import gzip
import json
from types import SimpleNamespace

import pytest

from evaluation import evalplus, gsm8k
from scripts import score_evalplus


def test_gsm8k_demos_and_strict_scoring(tmp_path):
    demo = {"question": "demonstration", "answer": "one <<1+1=2>>2\n#### 2"}
    (tmp_path / "gsm8k-train.jsonl").write_text((json.dumps(demo) + "\n") * 8)
    (tmp_path / "gsm8k-test.jsonl").write_text(
        json.dumps({"question": "test", "answer": "private\n#### -1,234"})
    )
    [(key, text, target)] = list(gsm8k.examples(tmp_path))
    assert (key, target) == ("GSM8K/0", "-1234")
    assert text.count("#### 2") == 8 and text.endswith("Question: test\nAnswer:")
    assert all(x not in text for x in ["<<", "private", "1,234"])
    assert gsm8k.extract("#### -1,234\n#### 99") == "-1234"
    assert gsm8k.extract("#### 3.0") == "3.0"
    assert gsm8k.extract("####42") is None
    rows = [gsm8k.score("#### -1,234", target), gsm8k.score("guess -1234.", target)]
    assert gsm8k.summarize(rows) == {
        "correct": 1,
        "extracted": 1,
        "extraction_pct": 50,
        "exact_match_pct": 50,
        "last_number_correct": 2,
        "last_number_pct": 100,
    }


def test_direct_completion_prompt(tmp_path):
    row = {
        "task_id": "Mbpp/2",
        "prompt": "\n  task\n\n",
        "canonical_solution": "hidden",
        "base_input": ["hidden"],
        "plus_input": ["hidden"],
    }
    with gzip.open(tmp_path / evalplus.FILES["mbpp"], "wt") as out:
        out.write(json.dumps(row) + "\n")
    assert list(evalplus.examples(tmp_path, "mbpp")) == [("Mbpp/2", "task\n", None)]


def test_evalplus_pass_at_one_and_integrity():
    def status(i, base, extra, valid=True):
        return {
            "task_id": str(i),
            "base_status": base,
            "plus_status": extra,
            "raw_syntax_ok": valid,
            "syntax_ok": valid,
            "has_entry_point": valid,
            "solution": "x" if valid else "",
        }

    rows = [
        status(0, "pass", "pass"),
        status(1, "fail", "pass"),
        status(2, "pass", "fail"),
        status(3, "timeout", "fail"),
        status(4, "fail", "fail", False),
    ]
    ids = [r["task_id"] for r in rows]
    result = evalplus.summarize(rows, ids)
    assert result["base"]["pass_at_1_pct"] == 40
    assert result["plus"] == {
        "pass": 1,
        "syntax_error": 1,
        "timeout": 1,
        "test_failure": 2,
        "pass_at_1_pct": 20,
    }
    assert result["empty_solutions"] == 1
    with pytest.raises(ValueError, match="coverage"):
        evalplus.summarize(rows[:-1], ids)
    rows[0]["base_status"] = "bad"
    with pytest.raises(ValueError, match="status"):
        evalplus.summarize(rows, ids)


def test_container_isolation():
    cmd = score_evalplus.sandbox("test")
    assert all(
        flag in cmd
        for flag in (
            "--network=none",
            "--user=65534:65534",
            "--cap-drop=ALL",
            "--read-only",
            "--security-opt=no-new-privileges",
            "--pull=never",
            "--pids-limit=256",
        )
    )
    assert not set(cmd) & {"-v", "--mount", "--privileged", "--gpus"}
    assert "@sha256:" in evalplus.IMAGE
    compile(cmd[-1], "<container>", "exec")


def test_trim_and_resume(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    import torch

    from evaluation.generation import Completion
    from scripts import evaluate_generation as gen

    prompt = gen.Prompt("GSM8K/0", [1, 2], "prompt", "5")
    row = gen.record("gsm8k", prompt, " 7\nQuestion: next\n#### 5", 10, "eos")
    assert row["prediction"] == " 7" and not row["correct"]
    assert (
        gen.record("mbpp", prompt, "def f(): pass\nassert False", 10, "eos")["prediction"]
        == "def f(): pass"
    )
    assert (
        gen.record("humaneval", prompt, "    pass\n\ndef other():", 10, "eos")[
            "prediction"
        ].rstrip()
        == "    pass"
    )
    monkeypatch.setattr(
        gen.gsm8k, "examples", lambda raw: [("GSM8K/0", "abc", "5"), ("GSM8K/1", "a", "6")]
    )
    monkeypatch.setitem(gen.EXPECTED, "gsm8k-test.jsonl", 2)
    tokenizer = SimpleNamespace(
        encode=lambda text, **kw: SimpleNamespace(ids=[1] * len(text)),
        decode=lambda tokens, **kw: "#### 5",
    )
    with pytest.raises(ValueError, match="fit"):
        gen.prompts(tmp_path, "gsm8k", tokenizer, 514)
    args = SimpleNamespace(
        data_dir=tmp_path,
        output_dir=tmp_path,
        batch_size=2,
        max_gap=4,
        precision="fp32",
        resume=False,
        humaneval_indent=False,
    )
    monkeypatch.setattr(
        gen,
        "generate",
        lambda adapter, prompts, *a, **kw: [Completion([1], "eos") for _ in prompts],
    )

    def run():
        return gen.evaluate_task(
            args, "gsm8k", SimpleNamespace(seq_len=2048), tokenizer, torch.device("cpu"), 0, 1
        )

    result = run()
    assert result["exact_match_pct"] == 50
    args.resume = True
    assert run()["ranks"][0]["reused"] == 2
    part = tmp_path / "gsm8k" / "part-00000.jsonl"
    part.write_text(part.read_text().replace('"correct": true', '"correct": false'))
    with pytest.raises(ValueError, match="Inconsistent"):
        run()


def test_rescore_is_separate_and_checks_source(tmp_path, monkeypatch):
    source = tmp_path / "generation" / "mbpp"
    source.mkdir(parents=True)
    raw = tmp_path / "raw"
    raw.mkdir()
    task = "Mbpp/7"
    with gzip.open(raw / evalplus.FILES["mbpp"], "wt") as out:
        out.write(json.dumps({"task_id": task, "prompt": "test"}) + "\n")
    path = source / "predictions.jsonl"
    path.write_text(json.dumps({"task_id": task}) + "\n")
    meta = {"predictions_sha256": score_evalplus.sha256(path), "task": "mbpp"}
    (source / "summary.json").write_text(json.dumps(meta))
    monkeypatch.setattr(score_evalplus, "fetch", lambda *a, **kw: None)

    def fake(payload, log):
        assert payload["evaluator_sha256"] == score_evalplus.EVALUATOR_SHA256
        return {
            "rows": [
                {
                    "task_id": task,
                    "base_status": "pass",
                    "plus_status": "fail",
                    "solution": "x",
                    "syntax_ok": True,
                    "raw_syntax_ok": True,
                    "has_entry_point": True,
                }
            ]
        }

    monkeypatch.setattr(score_evalplus, "run_official", fake)
    dest = tmp_path / "rescored"
    result = score_evalplus.score_task(raw, source.parent, "mbpp", output_dir=dest)
    assert result["base"]["pass"] == 1 and result["plus"]["pass"] == 0
    assert not (source / "evalplus.json").exists()
    assert (dest / "mbpp" / "evalplus.json").exists()
    with pytest.raises(FileExistsError):
        score_evalplus.score_task(raw, source.parent, "mbpp", output_dir=dest)
    path.write_text("tamper")
    with pytest.raises(ValueError, match="checksum"):
        score_evalplus.score_task(raw, source.parent, "mbpp")


def test_indent_is_an_explicit_humaneval_only_diagnostic(tmp_path):
    with gzip.open(tmp_path / evalplus.FILES["humaneval"], "wt") as out:
        out.write(json.dumps({"task_id": "HumanEval/0", "prompt": "  task  "}) + "\n")
    assert next(evalplus.examples(tmp_path, "humaneval", indent=True))[1] == "task\n    "
    assert next(evalplus.examples(tmp_path, "humaneval"))[1] == "task\n"
    with pytest.raises(ValueError, match="only"):
        list(evalplus.examples(tmp_path, "mbpp", indent=True))
