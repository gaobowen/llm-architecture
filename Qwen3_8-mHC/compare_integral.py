"""Compare Qwen3.8-mHC, Integral and optionally KDA on matching optimizer steps."""

import argparse
import csv
import json
import sys
from importlib import import_module
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

metrics = import_module("HySparse2-Loom.compare_hybrid")


def compare(baseline, integral, steps, *, kda=None):
    runs = {"baseline": metrics.read_run(baseline), "integral": metrics.read_run(integral)}
    base, candidate = (cfg for cfg, _, _ in runs.values())
    if base["architecture"] != "qwen3.8-mhc" or candidate["architecture"] != "qwen3.8-integral-mhc":
        raise ValueError("Expected Qwen3.8-mHC and its Integral variant")
    metrics.validate_training(base, candidate)
    model = candidate["model"].copy()
    for key in ("integration_rank", "integration_tau"):
        if model.pop(key) <= 0:
            raise ValueError(f"Invalid {key}")
    if model != base["model"] or model["residual_mode"] != "mhc":
        raise ValueError("Expected matching mHC backbones")
    if kda is not None:
        runs["kda"] = metrics.read_run(kda)
        k = runs["kda"][0]
        metrics.validate_training(base, k)
        if k["architecture"] != "qwen3.8-kda-mhc" or k["model"] != {
            **model,
            "kda_output_rank": 416,
        }:
            raise ValueError("Expected the matched 305M KDA model")
    return metrics.summarize_runs(runs, steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "integral", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--kda", type=Path)
    args = parser.parse_args()
    summary, rows = compare(args.baseline, args.integral, args.steps, kda=args.kda)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (args.output_dir / "steps.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
