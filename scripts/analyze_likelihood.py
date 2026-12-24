"""Verify saved likelihoods, compare choice rules and bootstrap paired book losses on CPU."""

import argparse
import csv
import json
import math
import sys
from itertools import pairwise
from pathlib import Path
from statistics import NormalDist

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import choices
from scripts.prepare_data import sha256

SEED, RESAMPLES = 42, 10_000


def wilson(correct, n):
    z = NormalDist().inv_cdf(0.975)
    p = correct / n
    mid = p + z**2 / (2 * n)
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return [(mid + sign * half) / (1 + z**2 / n) for sign in (-1, 1)]


def choice_metrics(summary, rows, questions):
    task = summary["task"]
    for question, row in zip(questions, rows, strict=True):
        if choices.classify(question, row["log_likelihood"]) != row:
            raise ValueError(f"Inconsistent prediction for {task} / {question['index']}")
    metrics = choices.summarize(task, rows)
    if any(summary[k] != v for k, v in metrics.items()):
        raise ValueError(f"Scoring mismatch for {task}")
    out = {"wilson95_acc": wilson(metrics["correct"], len(rows))}
    if "acc_norm" in metrics:
        changed = [r for r in rows if r["pred_norm"] != r["pred"]]
        out.update(
            wilson95_acc_norm=wilson(metrics["correct_norm"], len(rows)),
            changed=len(changed),
            raw_wrong_to_correct=sum(r["pred_norm"] == r["gold"] for r in changed),
            raw_correct_to_wrong=sum(r["pred"] == r["gold"] for r in changed),
        )
    return out


def book_metrics(summary, rows, books, stride, tail):
    expected = [
        ([i, start], min(stride, book["tokens"] - start))
        for i, book in enumerate(books)
        for start in range(0, book["tokens"], stride)
    ]
    nll = np.zeros(len(books))
    for (key, count), r in zip(expected, rows, strict=True):
        if r["key"] != key or r["tokens"] != count or not 0 <= r["nll"] < math.inf:
            raise ValueError(f"Invalid PG-19 window {key}")
        nll[key[0]] += r["nll"]
    tokens = sum(b["tokens"] for b in books)
    words = sum(b["words"] for b in books)
    total = math.fsum(r["nll"] for r in rows)
    if (
        summary["windows"] != len(expected)
        or summary["books"] != len(books)
        or summary["tokens"] != tokens
        or summary["words"] != words
        or summary["nll"] != total
        or not math.isclose(summary["token_ppl"], math.exp(total / tokens))
        or not math.isclose(summary["word_ppl"], math.exp(total / words))
        or not math.isclose(summary["loss"], total / tokens)
    ):
        raise ValueError("PG-19 summary mismatch")
    subset = [r for r in rows if r["key"][1] >= tail]
    size = sum(r["tokens"] for r in subset)
    return nll, {
        "tail_tokens": size,
        "tail_books": len({r["key"][0] for r in subset}),
        "tail_token_ppl": math.exp(math.fsum(r["nll"] for r in subset) / size) if size else None,
    }


def paired_delta(nll, base, tokens, sample, reference):
    # Resample the same books in both conditions. Preserve token weighting within a draw.
    diff = nll - base
    delta = diff[sample].sum(axis=1) / tokens[sample].sum(axis=1)
    return {
        f"books_lower_than_{reference}": int(sum(diff < 0)),
        f"books_higher_than_{reference}": int(sum(diff > 0)),
        "delta_nats_per_token": float(diff.sum() / tokens.sum()),
        "delta_nats_per_token_ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
    }


def analyze(data, run, books_csv=None):
    results = json.loads((run / "results.json").read_text())
    config = results["config"]
    if config["manifest_sha256"] != sha256(data / "manifest.json"):
        raise ValueError("Dataset checksum disagrees with run")
    manifest = json.loads((data / "manifest.json").read_text())
    books = manifest["books"]
    lengths = config["lengths"]
    expected = []
    for task in config["tasks"]:
        name = "pg19.bin" if task == "pg19" else task + ".jsonl"
        if sha256(data / name) != manifest["sha256"][name]:
            raise ValueError(f"Bad input checksum: {name}")
        expected.extend([f"pg19-{n}" for n in lengths] if task == "pg19" else [task])
    if [r["task"] for r in results["results"]] != expected:
        raise ValueError("Incomplete evaluation")
    out = {"choice": {}, "pg19": {}}
    losses = {}
    stride = config["stride"]
    tail = math.ceil(max(lengths) / stride) * stride
    for summary in results["results"]:
        task = summary["task"]
        path = run / task / "predictions.jsonl"
        if sha256(path) != summary["predictions_sha256"]:
            raise ValueError(f"Bad prediction checksum: {task}")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if task in choices.TASKS:
            with (data / f"{task}.jsonl").open() as source:
                out["choice"][task] = choice_metrics(summary, rows, map(json.loads, source))
        else:
            losses[task], out["pg19"][task] = book_metrics(summary, rows, books, stride, tail)
    if losses:
        reference = min(lengths)
        tokens = np.array([b["tokens"] for b in books])
        sample = np.random.default_rng(SEED).integers(0, len(books), (RESAMPLES, len(books)))
        for task, nll in losses.items():
            out["pg19"][task].update(
                paired_delta(nll, losses[f"pg19-{reference}"], tokens, sample, reference)
            )
        ordered = sorted(lengths)
        for prev, length in pairwise(ordered[1:]):
            task = f"pg19-{length}"
            out["pg19"][task]["vs_previous"] = paired_delta(
                losses[task], losses[f"pg19-{prev}"], tokens, sample, prev
            )
        out.update(
            tail_start_offset=tail,
            bootstrap={
                "unit": "book",
                "resamples": RESAMPLES,
                "seed": SEED,
                "delta": f"token-weighted natural log loss minus {reference} context",
            },
        )
        if books_csv:
            with books_csv.open("w", newline="") as file:
                csv_out = csv.writer(file, lineterminator="\n")
                csv_out.writerow(["book_id", "tokens", "words", *(f"nll_{n}" for n in lengths)])
                for i, book in enumerate(books):
                    csv_out.writerow(
                        [
                            book["id"],
                            book["tokens"],
                            book["words"],
                            *(v[i] for v in losses.values()),
                        ]
                    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--books-csv", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(analyze(args.data_dir, args.run_dir, args.books_csv), indent=2, allow_nan=False)
    )
