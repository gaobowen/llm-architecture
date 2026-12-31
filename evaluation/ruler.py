"""NVIDIA RULER v1 base protocol. Each task has equal weight in the final score."""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

from evaluation.batching import batches  # noqa: F401 - keep the original RULER API
from scripts.prepare_data import TOKENIZER_SHA256, sha256

BUDGETS = {
    "niah_single_1": 128,
    "niah_single_2": 128,
    "niah_single_3": 128,
    "niah_multikey_1": 128,
    "niah_multikey_2": 128,
    "niah_multikey_3": 128,
    "niah_multivalue": 128,
    "niah_multiquery": 128,
    "vt": 30,
    "cwe": 120,
    "fwe": 50,
    "qa_1": 32,
    "qa_2": 32,
}


@dataclass(frozen=True)
class Example:
    task: str
    index: int
    prompt: str
    inputs: int
    references: list[str]

    @property
    def budget(self):
        return BUDGETS[self.task]


def load_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["version"] != 1
        or manifest["protocol"] != "base"
        or manifest["tokenizer_sha256"] != TOKENIZER_SHA256
        or manifest["tasks"] != list(BUDGETS)
        or manifest["samples"] <= 0
        or not manifest["lengths"]
        or len(set(manifest["lengths"])) != len(manifest["lengths"])
    ):
        raise ValueError("Invalid RULER v1 manifest")
    return manifest


def load_examples(directory, manifest, length, tasks=None):
    rows = []
    tasks = list(BUDGETS) if tasks is None else tasks
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= BUDGETS.keys():
        raise ValueError("Expected distinct RULER tasks")
    for name in tasks:
        budget = BUDGETS[name]
        path = directory / str(length) / name / "test.jsonl"
        entry = manifest["files"][f"{length}/{name}"]
        if sha256(path) != entry["sha256"] or entry["max_new_tokens"] != budget:
            raise ValueError(f"Dataset checksum or budget mismatch: {length}/{name}")
        with path.open(encoding="utf-8") as f:
            group = list(map(json.loads, f))
        if len(group) != manifest["samples"] or len(group) != entry["count"]:
            raise ValueError(f"Wrong number of examples in {name}")
        for index, row in enumerate(group):
            if (
                row["index"] != index
                or not budget < row["length"] <= length
                or not row["outputs"]
                or not all(row["outputs"])
                or not row["answer_prefix"].strip()
            ):
                raise ValueError(f"Invalid example {name}/{index}")
            rows.append(
                Example(
                    name,
                    index,
                    row["input"] + row["answer_prefix"],
                    row["length"] - budget,
                    row["outputs"],
                )
            )
    return rows


def match(task, prediction, references):
    """string_match_part for QA, string_match_all (fraction of hits) elsewhere."""
    text = re.sub(r"[\x00-\x1f]", "\n", prediction.strip()).strip().lower()
    hits = [float(ref.lower() in text) for ref in references]
    return max(hits) if task.startswith("qa_") else sum(hits) / len(hits)


def read_part(path, batch):
    rows = list(map(json.loads, path.read_text().splitlines()))
    for row, example in zip(rows, batch, strict=True):
        if (
            row["task"] != example.task
            or row["index"] != example.index
            or row["input_tokens"] != example.inputs
            or not 0 <= row["generated_tokens"] <= example.budget
            or row["finish_reason"] not in ("eos", "length")
            or row["score"] != match(example.task, row["prediction"], example.references)
        ):
            raise ValueError(f"Inconsistent saved prediction in {path.name}")
    return rows


def summarize(rows, tasks=None):
    scores = defaultdict(list)
    for r in rows:
        scores[r["task"]].append(r["score"])
    tasks = BUDGETS if tasks is None else tasks
    if not tasks or set(scores) != set(tasks):
        raise ValueError("Scored RULER tasks disagree with the requested selection")
    by_task = {name: round(sum(scores[name]) / len(scores[name]) * 100, 2) for name in tasks}
    return {
        "score": round(mean(by_task.values()), 2),
        "by_task": by_task,
        "examples": len(rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "generated_tokens": sum(r["generated_tokens"] for r in rows),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
        "empty_predictions": sum(not r["prediction"].strip() for r in rows),
    }
