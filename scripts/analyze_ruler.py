"""Verify a completed RULER run and diagnose distant and multi-target retrieval on CPU."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import ruler
from scripts.prepare_data import load_tokenizer, sha256


def retrieval(rows, examples, tokenizer, distance):
    distant = {}
    multiple = {}
    for row, ex in zip(rows, examples, strict=True):
        if not ex.task.startswith("niah_"):
            continue
        if len(ex.references) > 1:
            hits = sum(ref.lower() in row["prediction"].lower() for ref in ex.references)
            multiple.setdefault(ex.task, Counter())[hits] += 1
            continue
        stats = distant.setdefault(ex.task, {"eligible": 0, "hits": 0, "ambiguous": 0})
        answer = ex.references[0]
        if ex.prompt.count(answer) != 1:
            stats["ambiguous"] += 1
            continue
        encoded = tokenizer.encode(ex.prompt, add_special_tokens=False)
        last = encoded.char_to_token(ex.prompt.index(answer) + len(answer) - 1)
        if last is None or len(encoded.ids) != ex.inputs:
            raise ValueError(f"Token alignment failed for {ex.task}/{ex.index}")
        if ex.inputs - last - 1 < distance:
            continue
        stats["eligible"] += 1
        stats["hits"] += int(row["score"])
        if re.fullmatch("[0-9]{7}", answer):
            first = re.search(r"(?<![0-9])[0-9]{7}(?![0-9])", row["prediction"])
            correct = first is not None and first.group() == answer
            stats["first_number_hits"] = stats.get("first_number_hits", 0) + int(correct)
    return {"distant": distant, "multi_target_hit_histograms": multiple}


def analyze(data, run):
    manifest = ruler.load_manifest(data)
    result = json.loads((run / "results.json").read_text())
    config = result["config"]
    tasks = config.get("tasks")
    if tasks and config["budgets"] != {task: ruler.BUDGETS[task] for task in tasks}:
        raise ValueError("Generation budgets disagree with the selected tasks")
    if config["manifest_sha256"] != sha256(data / "manifest.json"):
        raise ValueError("Dataset checksum disagrees with run")
    if [r["length"] for r in result["results"]] != config["lengths"]:
        raise ValueError("Incomplete run")
    tokenizer = load_tokenizer(data / "tokenizer.json")
    distance = config["training_length"]
    out = {"min_distance": distance, "results": []}
    for summary in result["results"]:
        length = summary["length"]
        path = run / str(length) / "predictions.jsonl"
        if sha256(path) != summary["predictions_sha256"]:
            raise ValueError(f"Prediction checksum mismatch for {length}")
        examples = ruler.load_examples(data, manifest, length, tasks)
        examples.sort(key=lambda ex: (ex.task, ex.index))
        rows = ruler.read_part(path, examples)
        if any(summary[k] != value for k, value in ruler.summarize(rows, tasks).items()):
            raise ValueError(f"Scoring mismatch for {length}")
        metrics = retrieval(rows, examples, tokenizer, distance)
        out["results"].append({"length": length, **metrics})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.data_dir, args.run_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
