"""Score key swaps. Keep A/B and model observations paired during resampling."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import key_binding as kb
from scripts.prepare_data import sha256

MODELS = ("hysparse2", "hysparse2-loom")
MODES = ("free", "separator", "ranked")
DRAWS = 10_000
META = ("count", "distances", "wanted", "alternate", "prompt_sha256")
INTERVALS = (
    "first",
    "first_gap",
    "both_first",
    "recall",
    "swap_gap",
    "f1",
    "exact",
    "wrong_key",
    "prefix_recall",
    "first_contribution",
    "later_contribution",
    "prefix_gap",
    "prefix_exact",
    "prefix_wrong",
    "prefix_other",
    "later_hit",
    "later_gap",
    "two",
)


def score(row, mode):
    arm = row[mode]
    values = arm["values"]
    wanted = set(row["wanted"])
    alternate = set(row["alternate"])
    n = len(wanted)
    m = arm["distinct"]
    seen = set(values) - {-1}
    if not (len(seen) <= m <= len(values)) or not seen <= set(range(kb.VALUES)):
        raise ValueError("Invalid retrieved positions")
    if mode == "ranked" and (m != 6 or len(values) != 6):
        raise ValueError("Need six distinct predictions")
    matches = len(seen & wanted)
    wrong = len(seen - wanted)
    other = m - len(seen)
    first = values[0] if values else None
    prefix = set(values[:n]) - {-1}
    later = set(values[1:n]) - {-1, first}
    hits = len(prefix & wanted)
    alt_hits = len(seen & alternate)
    # All ranked prefixes are distinct. For free text, explicitly count repeats
    # separately and never credit a target more than once.
    return {
        "first": first in wanted,
        "first_gap": int(first in wanted) - int(first in alternate),
        "first_wrong": first in seen - wanted,
        "first_other": first == -1,
        "empty": not values,
        "returned": m,
        "correct": matches,
        "incorrect_key": wrong,
        "absent": other,
        "wrong_key": wrong > 0,
        "repeated": len(values) > m,
        "precision": matches / m if m else 0.0,
        "recall": matches / n,
        "f1": 2 * matches / (m + n),
        "complete": matches == n,
        "two": matches >= 2,
        "exact": matches == n == m,
        "swap_recall": alt_hits / n,
        "swap_gap": (matches - alt_hits) / n,
        "prefix_recall": hits / n,
        "first_contribution": int(first in wanted) / n,
        "later_contribution": len(later & wanted) / n,
        "prefix_wrong": len(prefix - wanted) / n,
        "prefix_other": values[:n].count(-1) / n,
        "prefix_gap": (hits - len(prefix & alternate)) / n,
        "prefix_exact": hits == n,
        "later_hit": len(later & wanted) / (n - 1),
        "later_swap": len(later & alternate) / (n - 1),
        "later_gap": (len(later & wanted) - len(later & alternate)) / (n - 1),
    }


def check(rows):
    design = Counter()
    for (length, task, pair, side), r in rows.items():
        n = r["count"]
        peer = rows[length, task, pair, 1 - side]
        if (
            n != len(set(r["wanted"]))
            or n not in kb.COUNTS
            or not set(r["wanted"]) <= set(range(kb.VALUES))
            or set(r["wanted"]) & set(r["alternate"])
            or r["wanted"] != peer["alternate"]
            or r["distances"] != peer["distances"]
            or len(r["distances"]) != kb.VALUES
            or min(r["distances"]) < 128
            or n != peer["count"]
            or r["prompt_sha256"] == peer["prompt_sha256"]
            or r["wanted"] != rows[kb.LENGTHS[0], task, pair, side]["wanted"]
        ):
            raise ValueError("Invalid A/B design or target counts")
        design[length, task, n] += 1
    if len(set(design.values())) != 1 or len(design) != len(kb.LENGTHS) * len(kb.TASKS) * len(
        kb.COUNTS
    ):
        raise ValueError("Unbalanced target counts")


def load(directory, model):
    meta = json.loads((directory / "results.json").read_text())
    cfg = meta["config"]
    if (
        cfg["adapter"] != model
        or cfg["git"]["dirty"]
        or cfg["checkpoint_step"] != 67857
        or cfg["budget"] != kb.BUDGET
        or cfg["beam_predictions"] > cfg["budget"]
        or cfg["world"] != 8
        or cfg["precision"] != "bf16"
        or cfg["values"] != kb.VALUES
        or cfg["slots"] != 6
        or cfg["beam_width"] != 3
        or cfg["beam_predictions"] != 126
    ):
        raise ValueError("Check decoding protocol")
    records = {}
    for part in meta["results"]:
        length = part["length"]
        path = directory / str(length) / "records.jsonl"
        if (
            sha256(path) != part["sha256"]
            or part["count"] != 4 * cfg["pairs"]
            or len(part["ranks"]) != cfg["world"]
            or sum(x["examples"] for x in part["ranks"]) != part["count"]
        ):
            raise ValueError("Incomplete or modified evaluation")
        for row in map(json.loads, path.read_text().splitlines()):
            key = length, row["task"], row["pair"], row["side"]
            if key in records:
                raise ValueError("Duplicate key")
            records[key] = row
    if set(records) != {
        (n, t, p, s)
        for n in kb.LENGTHS
        for t in kb.TASKS
        for p in range(cfg["pairs"])
        for s in (0, 1)
    }:
        raise ValueError("Missing prompts")
    check(records)
    return meta, records


def metrics(data, keys, mode):
    entries = []
    for key in keys:
        row = data[key]
        peer = data[(*key[:-1], 1 - key[-1])]
        record = score(row, mode)
        a = row[mode]["values"]
        b = peer[mode]["values"]
        record["both_first"] = bool(record["first"] and b and b[0] in peer["wanted"])
        record["unchanged_first"] = bool(a and b and a[0] >= 0 and a[0] == b[0])
        entries.append(record)
    return {k: np.asarray([r[k] for r in entries], dtype=float) for k in entries[0]}


def contrast(a, b, weights):
    # One row per question. Average each pair before drawing documents.
    delta = np.stack([b[name] - a[name] for name in INTERVALS], axis=-1)
    pairs = delta.reshape(-1, 2, delta.shape[-1]).mean(axis=1)
    sample = weights @ pairs
    bounds = np.percentile(sample, [2.5, 97.5], axis=0)
    return {
        k: {
            "change_pp": round(float(100 * pairs[:, i].mean()), 6),
            "ci95_pp": (100 * bounds[:, i]).round(6).tolist(),
        }
        for i, k in enumerate(INTERVALS)
    }


def bootstrap(keys):
    if keys != sorted(keys):
        raise ValueError("Sort pairs by task and target count before sampling")
    design = Counter((task, count) for task, count, _ in keys)
    rng = np.random.default_rng(42)
    draws = [rng.multinomial(n, [1 / n] * n, size=DRAWS) for n in design.values()]
    return np.concatenate(draws, axis=1) / len(keys)


def analyze(root, out):
    runs = {}
    records = {}
    for m in MODELS:
        runs[m], records[m] = load(root / m, m)
    base, loom = [records[m] for m in MODELS]
    cfg1, cfg2 = [runs[m]["config"] for m in MODELS]
    for field in set(cfg1) | set(cfg2):
        if field not in ("adapter", "checkpoint_sha256") and cfg1.get(field) != cfg2.get(field):
            raise ValueError(f"Different settings: {field}")
    if base.keys() != loom.keys() or any(base[k][f] != loom[k][f] for k in base for f in META):
        raise ValueError("Unpaired prompts")
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "runs": runs,
        "bootstrap": {"draws": DRAWS, "seed": 42, "unit": "A/B pair within task and count"},
        "min_distance": min(min(r["distances"]) for r in base.values()),
        "lengths": {},
    }
    flat = []
    for length in kb.LENGTHS:
        result = {}
        docs = sorted(
            (task, r["count"], i)
            for (n, task, i, side), r in base.items()
            if n == length and side == 0
        )
        keys = [(length, t, i, s) for t, _, i in docs for s in (0, 1)]
        weights = bootstrap(docs)
        for mode in MODES:
            tables = [metrics(records[m], keys, mode) for m in MODELS]
            block = {"loom_minus_baseline": contrast(*tables, weights)}
            for model, table in zip(MODELS, tables, strict=True):
                for j, k in enumerate(keys):
                    raw = records[model][k]
                    v = raw[mode]
                    flat.append(
                        {
                            "length": length,
                            "task": k[1],
                            "pair": k[2],
                            "side": k[3],
                            "count": raw["count"],
                            "model": model,
                            "mode": mode,
                            "prompt_sha256": raw["prompt_sha256"],
                            "wanted": " ".join(map(str, raw["wanted"])),
                            "positions": " ".join("X" if i < 0 else str(i) for i in v["values"]),
                            "tokens": v.get("tokens", 54),
                            **{f: round(float(x[j]), 8) for f, x in table.items()},
                        }
                    )
                stats = {"ci95_pp": {}}
                for field in ("swap_gap", "prefix_gap", "first_gap", "later_gap"):
                    means = table[field].reshape(-1, 2).mean(axis=1)
                    stats["ci95_pp"][field] = (
                        np.percentile(100 * (weights @ means), [2.5, 97.5]).round(6).tolist()
                    )
                for task in ("all", *kb.TASKS):
                    for count in (0, *kb.COUNTS):
                        mask = np.array(
                            [
                                (task == "all" or t == task) and (not count or c == count)
                                for t, c, _ in docs
                                for _ in range(2)
                            ]
                        )
                        label = task + (f"_{count}" if count else "")
                        stats[label] = {
                            "n": int(mask.sum()),
                            **{f: round(float(x[mask].mean()), 9) for f, x in table.items()},
                        }
                block[model] = stats
            result[mode] = block
        summary["lengths"][length] = result
    summary["output_tokens"] = {
        m: {
            mode: sum(r["tokens"] for r in flat if r["mode"] == mode and r["model"] == m)
            for mode in MODES
        }
        for m in MODELS
    }
    with (out / "questions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run_dir, args.output_dir)
