"""Pair the two eight-GPU RULER diagnostics by length, task and item, without text or weights."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

MODELS = ("hysparse2", "hysparse2-loom")
TASKS = ("niah_multivalue", "niah_multiquery")
LENGTHS = (2048, 4096, 8192, 16384)
OTHER = ~np.eye(4, dtype=bool)


def records(directory, model, separator):
    meta = json.loads((directory / "results.json").read_text())
    cfg = meta["config"]
    if (
        cfg["adapter"] != model
        or cfg["checkpoint_step"] != 67857
        or cfg["samples_per_task"] != 100
        or cfg["precision"] != "bf16"
        or cfg["world"] != 8
        or cfg["git"]["dirty"]
        or bool(cfg.get("separator")) != separator
        or cfg["generate_lists"] == separator
    ):
        raise ValueError("Unexpected run protocol")
    data = {}
    for case in meta["results"]:
        length = case["length"]
        path = directory / str(length) / "records.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError("Corrupt record file")
        rows = list(map(json.loads, path.read_text().splitlines()))
        if len(rows) != case["count"] or len(case["ranks"]) != cfg["world"]:
            raise ValueError("Missing batch or rank")
        if not separator and {r["rank"] for r in rows if r["verified"]} != set(range(cfg["world"])):
            raise ValueError("Incomplete native output check")
        for row in rows:
            key = (length, row["task"], row["index"])
            if key in data or length != row["length"]:
                raise ValueError("Duplicate or mismatched record")
            data[key] = row
    if set(data) != {(n, t, i) for n in LENGTHS for t in TASKS for i in range(100)}:
        raise ValueError("Incomplete four-target grid")
    return meta, data


def probe_metrics(row):
    result = {}
    # Use the same distant set for both slots. Each target is strictly outside
    # the 128-token window even at the earlier of the two digit-start queries.
    far = np.array(row["positions"]) + 6 <= row["inputs"] + 1 - 128
    if far.sum() < 2:
        raise ValueError("Need at least one new distant target for every first number")
    new = OTHER & far[None, :]
    coverage = np.asarray(row["coverage"], dtype=bool)
    result["distant"] = int(far.sum())
    result["distant_groups"] = int(new.sum())
    result["full_first"] = coverage[:, 0, far].any(0).all(-1).mean()
    second = coverage[:, 1:][:, new]
    result["any_new"] = second.any(0).any(-1).mean()
    result["full_new"] = second.any(0).all(-1).mean()
    result["both_full_new"] = second.all(0).all(-1).mean()
    result["full_new_count"] = int(second.any(0).all(-1).sum())
    for idx, v in enumerate(second, 1):
        result[f"anchor{idx}_coverage"] = v.mean()
        result[f"anchor{idx}_full"] = v.all(-1).mean()
    for name in ("anchor", "sparse"):
        w = np.asarray(row[name])
        if not ((w >= 0).all() and (w.sum(-1) <= 1.00001).all()):
            raise ValueError("Invalid attention mass")
        result[name + "_first_mass"] = w[:, 0].sum(-1).mean()
        result[name + "_all_mass"] = w[:, 1:].sum(-1).mean()
        result[name + "_new_mass"] = w[:, 1:][:, OTHER].mean() * 3
        result[name + "_prior_mass"] = w[:, 1:][:, ~OTHER].mean()
        result[name + "_distant_each"] = w[:, 1:][:, new].mean()
        for layer, vals in enumerate(w, 1):
            result[f"{name}{layer}_new_mass"] = vals[1:][OTHER].mean() * 3
    result["same_digit_mass"] = np.asarray(row["digit"])[:, 1].reshape(4, 4)[new].mean()
    for mode in ("clean", "include", "boost", "remove"):
        arm = row[mode]
        first = np.asarray(arm["first_hit"])
        hits = np.asarray(arm["second_hit"])
        lp = np.asarray(arm["second_lp"])
        if first.sum() > 1 or hits.sum(-1).max() > 1 or not np.isfinite(lp).all():
            raise ValueError("Inconsistent candidate scores")
        prefix = mode + "_"
        result[prefix + "first"] = first.any()
        result[prefix + "comma"] = np.mean(arm["comma"])
        result[prefix + "new"] = (hits & OTHER).any(-1).mean()
        result[prefix + "repeat"] = hits.trace() / 4
        result[prefix + "new_lp"] = lp[OTHER].mean()
        result[prefix + "repeat_lp"] = lp.trace() / 4
        result[prefix + "best_new"] = (lp.argmax(-1) != np.arange(4)).mean()
    return result


def reduce_case(row, pair):
    out = probe_metrics(row)
    if pair["original_match"] and pair["free"] != row["generation"]:
        raise ValueError("Disagreement on archived output")
    out.update(
        original_match=pair["original_match"], eligible=pair["eligible"], changed=pair["changed"]
    )
    for name, g in (
        ("archive", row["generation"]),
        ("free", pair["free"]),
        ("separator", pair["separator"]),
        *row["lists"].items(),
    ):
        out[name + "_score"] = g["hits"] / 4
        out[name + "_two"] = g["hits"] >= 2
        out[name + "_four"] = g["hits"] == 4
        out[name + "_repeated"] = g["repeated"]
        if "slots" in g:
            for j, ref in enumerate(g["slots"]):
                out[f"{name}_slot{j + 1}_correct"] = ref >= 0
                out[f"{name}_slot{j + 1}_new"] = ref >= 0 and ref not in g["slots"][:j]
        if "numbers" in g:
            correct = g["first"] >= 0
            out[name + "_first_correct"] = correct
            out[name + "_then_comma"] = correct and g["comma"]
            out[name + "_then_period"] = correct and g["period"]
            out[name + "_repeat_only"] = g["repeat_only"]
            out[name + "_two_strict"] = g["distinct"] >= 2
    return out


def intervals(arrays):
    """Use paired question resampling within task. Four first-slot choices stay together."""
    rng = np.random.default_rng(42)
    weights = np.hstack([rng.multinomial(100, [0.01] * 100, size=10000) for _ in TASKS]) / 200
    base, loom = arrays
    contrasts = {
        f"loom_minus_base_{k}": loom[k] - base[k]
        for k in (
            "free_score",
            "free_two",
            "separator_score",
            "separator_two",
            "greedy_score",
            "beam_score",
            "unique_score",
            "unique_four",
            "full_new",
            "sparse_new_mass",
            "clean_new",
            "clean_comma",
            "free_then_period",
        )
    }
    for k in ("score", "two"):
        contrasts[f"separator_gain_loom_minus_base_{k}"] = (
            loom["separator_" + k]
            - loom["free_" + k]
            - (base["separator_" + k] - base["free_" + k])
        )
    for name, arm in zip(MODELS, arrays, strict=True):
        for new, old in [
            ("include_new", "clean_new"),
            ("boost_new", "include_new"),
            ("remove_new", "clean_new"),
            ("separator_score", "free_score"),
            ("separator_two", "free_two"),
            ("greedy_score", "free_score"),
            ("unique_score", "free_score"),
            ("beam_score", "greedy_score"),
            ("unique_score", "beam_score"),
        ]:
            contrasts[f"{name}_{new}_minus_{old}"] = arm[new] - arm[old]
    out = {}
    sampled = weights @ np.column_stack(list(contrasts.values()))
    for i, (key, values) in enumerate(contrasts.items()):
        out[key] = {
            "delta_pp": round(100 * values.mean(), 6),
            "ci95_pp": np.round(100 * np.percentile(sampled[:, i], [2.5, 97.5]), 6).tolist(),
        }
    return out


def analyze(probes, separators, output):
    runs = {}
    measurements = {}
    for model in MODELS:
        pm, raw = records(probes / model, model, False)
        sm, paired = records(separators / model, model, True)
        runs[model] = {"probe": pm, "separator": sm}
        for field in [
            "checkpoint_sha256",
            "manifest_sha256",
            "reference_sha256",
            "training_length",
            "seed",
        ]:
            if pm["config"][field] != sm["config"][field]:
                raise ValueError("Runs are not paired")
        for key in raw:
            measurements[model, *key] = reduce_case(raw[key], paired[key])
    if len({v["probe"]["config"]["manifest_sha256"] for v in runs.values()}) != 1:
        raise ValueError("Input mismatch")
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "trials": runs,
        "bootstrap": {"seed": 42, "replicates": 10000, "unit": "question, stratified by task"},
        "lengths": {},
    }
    with (output / "questions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        fields = list(next(iter(measurements.values())))
        writer.writerow(["model", "length", "task", "index", *fields])
        for key, v in sorted(measurements.items()):
            writer.writerow([*key, *[f"{float(v[f]):.9g}" for f in fields]])
    for n in LENGTHS:
        entry = {}
        arms = []
        for model in MODELS:
            entry[model] = {}
            for task in (*TASKS, "all"):
                items = [
                    measurements[model, n, t, i]
                    for t in TASKS
                    if task in (t, "all")
                    for i in range(100)
                ]
                arr = {k: np.array([x[k] for x in items], dtype=float) for k in fields}
                if task == "all":
                    arms.append(arr)
                    for name, keep in (
                        ("all_distant", arr["distant"] == 4),
                        ("has_local", arr["distant"] < 4),
                    ):
                        if keep.any():
                            entry[model][name] = {
                                "n": int(keep.sum()),
                                **{
                                    k: round(float(arr[k][keep].mean()), 10)
                                    for k in (
                                        "clean_new",
                                        "include_new",
                                        "boost_new",
                                        "remove_new",
                                        "free_score",
                                        "free_first_correct",
                                        "free_two",
                                        "separator_score",
                                        "unique_score",
                                        "unique_four",
                                    )
                                },
                            }
                if not all(np.isfinite(x).all() for x in arr.values()):
                    raise ValueError("Nonfinite metrics")
                entry[model][task] = {
                    "n": len(items),
                    **{k: round(float(v.mean()), 10) for k, v in arr.items()},
                }
        entry["paired"] = intervals(arms)
        summary["lengths"][n] = entry
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("probes", "separators", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    analyze(args.probes, args.separators, args.output_dir)
