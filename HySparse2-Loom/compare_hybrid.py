"""Align HySparse2 baselines and optional Qwen3.8-mHC by optimizer step and token count."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

if __package__:
    from .compare import read_run, validate_pair, validate_protocol, validate_training
else:
    from compare import read_run, validate_pair, validate_protocol, validate_training


def window(updates, first, last, cfg):
    records = [updates[i] for i in range(first, last + 1)]
    losses = [r["loss"] for r in records]
    norms = [r["grad_norm"] for r in records]
    rates = [r["tokens_per_second"] for r in records]
    return {
        "first_step": first,
        "last_step": last,
        "steps": len(records),
        "loss": statistics.fmean(losses),
        "loss_std": statistics.pstdev(losses),
        "grad_median": statistics.median(norms),
        "grad_p95": statistics.quantiles(norms, n=100, method="inclusive")[94]
        if len(norms) > 1
        else norms[0],
        "grad_max": max(norms),
        "grad_max_step": first + norms.index(max(norms)),
        "clipped": sum(n > cfg["grad_clip"] for n in norms),
        "tokens_per_second": statistics.harmonic_mean(rates),
        "loop_seconds": math.fsum(cfg["tokens_per_step"] / v for v in rates),
    }


def compare(baseline, loom, candidate, steps, *, gr=False, qwen38=None):
    name = "gr" if gr else "hybrid"
    expected = "hysparse2-gr" if gr else "hysparse2-hybrid-loom"
    runs = {
        k: read_run(path) for k, path in (("baseline", baseline), ("loom", loom), (name, candidate))
    }
    a, b, h = (config for config, _, _ in runs.values())
    if a.get("architecture", "hysparse2") != "hysparse2" or h.get("architecture") != expected:
        raise ValueError(f"Expected HySparse2 baseline and {expected} candidate")
    validate_pair(a, b)
    validate_protocol(a, h)
    if gr:
        if a["model"]["residual_mode"] != "mhc_identity" or h["model"] != {
            **a["model"],
            "residual_mode": "gr",
            "gr_rank": 2,
        }:
            raise ValueError("Expected the rank-2 GR substitution only")
    else:
        if any(h["model"][k] != v for k, v in a["model"].items()):
            raise ValueError("Hybrid mHC layout or FFN differs from baseline")
        for k in ("memory_slots", "memory_intermediate_size", "port_width"):
            if h["model"][k] != b["model"][k]:
                raise ValueError(f"Hybrid Loom size mismatch: {k}")
        if h["model"]["loom_intermediate_size"] != b["model"]["intermediate_size"]:
            raise ValueError("Hybrid Loom FFN size differs")
    if qwen38 is not None:
        runs["qwen38"] = read_run(qwen38)
        q = runs["qwen38"][0]
        if q.get("architecture") != "qwen3.8-mhc" or q["model"]["residual_mode"] != "mhc":
            raise ValueError("Expected Qwen3.8 with full mHC")
        validate_training(a, q)
        for key in ("vocab_size", "hidden_size", "tie_word_embeddings", "mhc_streams"):
            if q["model"][key] != a["model"][key]:
                raise ValueError(f"Qwen3.8 model mismatch: {key}")
    if b["model"].get("embed_address_norm", False) or any(
        cfg.get("loom_embed_bias_clip") is not None for cfg, _, _ in runs.values()
    ):
        raise ValueError("Use the original global-clipping Loom comparison")
    return summarize_runs(runs, steps)


def summarize_runs(runs, steps):
    """Align already protocol-checked runs around the baseline."""
    a = runs["baseline"][0]
    if steps < 1 or any(len(u) < steps for _, u, _ in runs.values()):
        raise ValueError("Missing requested optimizer steps")
    points = {i for i in runs["baseline"][2] if i <= steps}
    if any({i for i in val if i <= steps} != points for _, _, val in runs.values()):
        raise ValueError("Validation intervals do not match")
    rows = []
    for i in range(1, steps + 1):
        ref = runs["baseline"][1][i]
        row = {"step": i, "tokens": ref["tokens"], "lr": ref["lr"]}
        for name, (cfg, updates, val) in runs.items():
            r = updates[i]
            if r["lr"] != ref["lr"] or r["tokens"] != ref["tokens"]:
                raise ValueError(f"Budget mismatch at step {i}")
            peaks = r["peak_bytes_per_rank"]
            if len(peaks) != cfg["layout"]["world_size"] or max(peaks) != r["max_peak_bytes"]:
                raise ValueError(f"Invalid per-rank peaks at step {i}")
            for field in ("loss", "grad_norm", "tokens_per_second", "max_peak_bytes"):
                if not math.isfinite(r[field]) or r[field] < 0:
                    raise ValueError(f"Invalid {field} at step {i}")
                row[f"{name}_{field}"] = r[field]
            if r["tokens_per_second"] == 0 or (i in val and not math.isfinite(val[i])):
                raise ValueError(f"Invalid measurement at step {i}")
            row[f"{name}_val_loss"] = val.get(i)
        rows.append(row)
    warm = a["wsd"]["warmup_steps"]
    intervals = {"all": (1, steps), "last_100": (max(1, steps - 99), steps)}
    if warm:
        intervals["warmup"] = (1, min(steps, warm))
    if steps > warm:
        intervals["post_warmup"] = (warm + 1, steps)
    summary = {"steps": steps, "tokens": rows[-1]["tokens"], "validation_steps": sorted(points)}
    for name, (cfg, updates, val) in runs.items():
        peaks = [
            max(rank)
            for rank in zip(
                *(updates[i]["peak_bytes_per_rank"] for i in range(1, steps + 1)), strict=True
            )
        ]
        summary[name] = {
            "config": cfg,
            "peak_bytes_per_rank": peaks,
            "max_peak_gib": max(peaks) / 2**30,
            "val_loss": val.get(steps),
            **{key: window(updates, first, last, cfg) for key, (first, last) in intervals.items()},
        }
    return summary, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "loom", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    candidate = parser.add_mutually_exclusive_group(required=True)
    candidate.add_argument("--hybrid", type=Path)
    candidate.add_argument("--gr", type=Path)
    parser.add_argument("--qwen38", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    summary, rows = compare(
        args.baseline,
        args.loom,
        args.gr or args.hybrid,
        args.steps,
        gr=args.gr is not None,
        qwen38=args.qwen38,
    )
    args.output_dir.mkdir(exist_ok=True, parents=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (args.output_dir / "steps.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
