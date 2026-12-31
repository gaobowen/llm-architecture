"""Compare two HySparse2 runs at matched token counts, including interrupted runs."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def read_run(directory):
    config = json.loads((directory / "config.json").read_text())
    updates, validation = {}, {}
    with (directory / "metrics.jsonl").open() as f:
        for line in f:
            if not line.endswith("\n"):  # A live writer may still be flushing the last record.
                break
            event = json.loads(line)
            step = event["step"]
            if event["event"] == "resume":
                updates = {k: v for k, v in updates.items() if k <= step}
                validation = {k: v for k, v in validation.items() if k <= step}
            elif event["event"] == "train":
                if step != len(updates) + 1 or event["tokens"] != step * config["tokens_per_step"]:
                    raise ValueError("Expected consecutive --log-every 1 records")
                updates[step] = event
            elif event["event"] == "validation":
                validation[step] = event["val_loss"]
    return config, updates, validation


def validate_pair(base, loom):
    base_arch = base.get("architecture", "hysparse2")
    if (
        base_arch not in ("hysparse2", "hysparse2-loom")
        or loom.get("architecture") != "hysparse2-loom"
    ):
        raise ValueError("Expected a HySparse2 or Loom baseline and a Loom candidate")
    if base_arch == "hysparse2-loom" and base["model"] != loom["model"]:
        raise ValueError("Mismatched Loom architecture")
    validate_protocol(base, loom)


def validate_training(base, other):
    for key in (
        "manifest_sha256",
        "tokens_per_step",
        "layout",
        "eval_batches",
        "seed",
        "precision",
        "device",
        "wsd",
        "muon",
        "adamw",
        "grad_clip",
    ):
        if base[key] != other[key]:
            raise ValueError(f"Mismatched training protocol: {key}")


def validate_protocol(base, loom):
    validate_training(base, loom)
    for key, value in base["model"].items():
        if key not in ("intermediate_size", "residual_mode") and loom["model"][key] != value:
            raise ValueError(f"Mismatched backbone: {key}")


def compare(baseline, candidate):
    base, original, original_val = read_run(baseline)
    loom, current, current_val = read_run(candidate)
    validate_pair(base, loom)
    if not current or len(current) > len(original):
        raise ValueError("No common prefix or missing baseline updates")
    rows = []
    elapsed = [0.0, 0.0]
    peak = [0, 0]
    for step, new in current.items():
        old = original[step]
        if old["lr"] != new["lr"]:
            raise ValueError(f"Learning rate differs at step {step}")
        for i, record in enumerate((old, new)):
            elapsed[i] += loom["tokens_per_step"] / record["tokens_per_second"]
            peak[i] = max(peak[i], record["max_peak_bytes"] or 0)
        if step not in (1, 5, len(current)) and step not in current_val and step % 100:
            continue
        first = max(1, step - 99)
        row = {"step": step, "tokens": new["tokens"], "loss_from_step": first}
        for i, (label, metrics, val) in enumerate(
            (("baseline", original, original_val), ("loom", current, current_val))
        ):
            row[label + "_loss"] = math.fsum(metrics[j]["loss"] for j in range(first, step + 1)) / (
                step - first + 1
            )
            row[label + "_val_loss"] = val.get(step)
            if "grad_norm" in record:
                row[label + "_median_grad_norm"] = statistics.median(
                    metrics[j]["grad_norm"] for j in range(first, step + 1)
                )
            row[label + "_tokens_s"] = new["tokens"] / elapsed[i]
            row[label + "_peak_gib"] = peak[i] / 2**30 if peak[i] else None
        row["val_loss_delta"] = (
            current_val[step] - original_val[step]
            if step in current_val and step in original_val
            else None
        )
        row["throughput_change_pct"] = 100 * (elapsed[0] / elapsed[1] - 1)
        rows.append(row)
    return {
        "baseline_git": base["git"],
        "loom_git": loom["git"],
        "baseline_architecture": base.get("architecture", "hysparse2"),
        "baseline_bias_clip": base.get("loom_embed_bias_clip"),
        "loom_bias_clip": loom.get("loom_embed_bias_clip"),
        "steps": loom["wsd"]["total_steps"],
        "manifest_sha256": base["manifest_sha256"],
        "latest": rows[-1],
        "latest_validation": next(
            (r for r in reversed(rows) if r["val_loss_delta"] is not None), None
        ),
    }, rows


def save(baseline, candidate):
    summary, rows = compare(baseline, candidate)
    for ext in ("csv", "json"):
        path = candidate / ("comparison." + ext)
        temp = path.with_suffix("." + ext + ".tmp")
        with temp.open("w", newline="") as f:
            if ext == "json":
                json.dump(summary, f, allow_nan=False, indent=2)
                f.write("\n")
            else:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        temp.replace(path)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(save(args.baseline, args.run), ensure_ascii=False))
