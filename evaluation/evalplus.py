"""Prepare direct completions. No model-generated Python is executed by the host."""

import gzip
import json
from collections import Counter

FILES = {"humaneval": "HumanEvalPlus.jsonl.gz", "mbpp": "MbppPlus.jsonl.gz"}
IMAGE = "ganler/evalplus@sha256:26b118098bef281fe8dfe999bf05f1d5b45374b4e6c00161ec0f30592aef4740"
# Match the direct-completion provider in the pinned EvalPlus image.
COMMON = ("<|endoftext|>", "<|endofmask|>", "</s>", "\nif __name__", "\ndef main(", "\nprint(")
STOPS = {
    "humaneval": (*COMMON, "\ndef ", "\nclass ", "\nimport ", "\nfrom ", "\nassert "),
    "mbpp": (*COMMON, '\n"""', "\nassert"),
}


def examples(raw, task, *, indent=False):
    if indent and task != "humaneval":
        raise ValueError("The indentation diagnostic is only defined for HumanEval")
    with gzip.open(raw / FILES[task], "rt", encoding="utf-8") as f:
        for row in map(json.loads, f):
            yield row["task_id"], row["prompt"].strip() + "\n" + ("    " if indent else ""), None


def summarize(rows, expected_ids):
    """Count Plus only if both suites pass. Error buckets are mutually exclusive."""
    if not rows or [r["task_id"] for r in rows] != list(expected_ids):
        raise ValueError("EvalPlus task coverage mismatch")
    result = {"examples": len(rows)}
    for suite in ("base", "plus"):
        outcomes = Counter()
        for row in rows:
            statuses = [row["base_status"]]
            if suite == "plus":
                statuses.append(row["plus_status"])
            if not set(statuses) <= {"pass", "fail", "timeout"}:
                raise ValueError("Invalid EvalPlus status")
            if all(s == "pass" for s in statuses):
                outcome = "pass"
            elif not row["syntax_ok"]:
                outcome = "syntax_error"
            elif "timeout" in statuses:
                outcome = "timeout"
            else:
                outcome = "test_failure"
            outcomes[outcome] += 1
        result[suite] = {
            **{key: outcomes[key] for key in ("pass", "syntax_error", "timeout", "test_failure")},
            "pass_at_1_pct": 100 * outcomes["pass"] / len(rows),
        }
    result["raw_syntax_errors"] = sum(not row["raw_syntax_ok"] for row in rows)
    result["missing_entry_point"] = sum(not row["has_entry_point"] for row in rows)
    result["empty_solutions"] = sum(not row["solution"].strip() for row in rows)
    return result
