"""Distributed four-target RULER diagnosis using final weights and archived greedy outputs."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import ruler
from evaluation.adapters import ADAPTERS
from evaluation.batching import atomic_json, atomic_text, run_batches
from evaluation.multitarget import MODES, TASKS, diagnose, generation
from evaluation.number_lists import generate_lists, score_lists
from evaluation.runtime import add_runtime_args, prepare_output, run_distributed
from evaluation.separator import paired_batch
from scripts.prepare_data import load_tokenizer, sha256
from scripts.train import git_info


def read_part(path, batch):
    row = json.loads(path.read_text())
    if (
        len(batch) != 1
        or (row["task"], row["index"]) != (batch[0].task, batch[0].index)
        or not set(MODES) <= row.keys()
    ):
        raise ValueError("Unexpected diagnostic record")
    return [row]


def read_paired(path, batch):
    rows = list(map(json.loads, path.read_text().splitlines()))
    if [(r["task"], r["index"]) for r in rows] != [(ex.task, ex.index) for ex in batch]:
        raise ValueError("Batch mismatch")
    return rows


def load_cases(data, manifest, archive, metadata, length, limit, separator):
    case = next(item for item in metadata["results"] if item["length"] == length)
    path = archive / str(length) / "predictions.jsonl"
    if sha256(path) != case["predictions_sha256"]:
        raise ValueError("Archived predictions do not match recorded checksum")
    original = ruler.load_examples(data, manifest, length)
    examples = sorted(original, key=lambda x: (x.task, x.index))
    rows = ruler.read_part(path, examples)
    groups = []
    saved = {}
    for row, ex in zip(rows, examples, strict=True):
        if ex.task in TASKS and ex.index < limit:
            groups.append([ex])
            saved[ex.task, ex.index] = (
                row["prediction"] if separator else generation(row["prediction"], ex.references)
            )
    if len(groups) != 2 * limit:
        raise ValueError("Incomplete sample")
    if separator:
        # Preserve padding-free original batch composition and shortest prefix.
        cfg = metadata["config"]
        groups = [
            batch
            for batch in ruler.batches(original, cfg["batch_size"], cfg["max_gap"])
            if any((ex.task, ex.index) in saved for ex in batch)
        ]
    return groups, saved


def evaluate(args, device, rank, world):
    prepare_output(args.output_dir, rank)
    directory = {"hysparse2": "HySparse2", "hysparse2-loom": "HySparse2-Loom"}[args.adapter]
    reference = (
        Path(__file__).resolve().parents[1] / "docs" / directory / "evaluation" / "ruler.json"
    )
    metadata = json.loads(reference.read_text())
    old = metadata["config"]
    manifest = ruler.load_manifest(args.data_dir)
    tokenizer = load_tokenizer(args.data_dir / "tokenizer.json")
    if (
        old["manifest_sha256"] != sha256(args.data_dir / "manifest.json")
        or old["adapter"] != args.adapter
    ):
        raise ValueError("Reference data mismatch")
    if rank == 0 and sha256(args.checkpoint) != old["checkpoint_sha256"]:
        raise ValueError("Use the archived final checkpoint")
    if world > 1:
        dist.barrier()
    adapter = ADAPTERS[args.adapter](args.checkpoint, device)
    if adapter.step != old["checkpoint_step"] or adapter.seq_len != old["training_length"]:
        raise ValueError("Checkpoint step or training length mismatch")
    limit = args.samples or manifest["samples"]
    config = {
        key: old[key]
        for key in (
            "adapter",
            "manifest_sha256",
            "checkpoint_sha256",
            "checkpoint_step",
            "training_length",
            "seed",
        )
    }
    config.update(
        git=git_info(),
        world=world,
        precision=args.precision,
        samples_per_task=limit,
        lengths=args.lengths,
        tasks=TASKS,
        modes=MODES,
        generate_lists=args.generate_lists,
        separator=args.separator,
        reference_sha256=sha256(reference),
        device=str(device.type),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        torch=torch.__version__,
    )
    results = []
    if rank == 0:
        print(json.dumps(config), flush=True)
    for length in args.lengths:
        out = args.output_dir / str(length)
        out.mkdir(exist_ok=True)
        groups, saved = load_cases(
            args.data_dir, manifest, args.archive, metadata, length, limit, args.separator
        )
        first = True

        def predict(batch, length=length, saved=saved):
            nonlocal first
            if args.separator:
                return paired_batch(
                    adapter, batch, tokenizer, device, args.precision == "bf16", saved
                )
            ex = batch[0]
            result = diagnose(adapter, ex, tokenizer, device, args.precision == "bf16", first)
            if args.generate_lists:
                # Use only the original prompt. Score after committing all four slots.
                outputs = generate_lists(
                    adapter, tokenizer, ex.prompt, device, args.precision == "bf16"
                )
                result["lists"] = score_lists(outputs, ex.references)
            result.update(
                length=length,
                task=ex.task,
                index=ex.index,
                rank=rank,
                verified=first,
                generation=saved[ex.task, ex.index],
            )
            first = False
            return [result]

        result = run_batches(
            out,
            groups,
            device,
            rank,
            world,
            False,
            predict,
            read_paired if args.separator else read_part,
        )
        if rank == 0:
            rows, stats = result
            if args.separator:
                rows = [r for r in rows if r["target"]]
                for row in rows:
                    row.update(length=length, verified=row["original_match"])
            if len({(r["task"], r["index"]) for r in rows}) != 2 * limit:
                raise ValueError("Missing diagnosis rows")
            path = out / "records.jsonl"
            atomic_text(
                path,
                "".join(
                    json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in rows
                ),
            )
            block = {
                "length": length,
                "count": len(rows),
                "sha256": sha256(path),
                "ranks": stats,
                "verified": sum(r["verified"] for r in rows),
                "seconds": max(s["seconds"] for s in stats),
            }
            results.append(block)
            atomic_json(args.output_dir / "results.json", {"config": config, "results": results})
            print(
                f"{length}: {len(rows)} examples, {block['verified']} native checks, {block['seconds']:.1f}s",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--archive", type=Path, required=True, help="Original RULER predictions directory"
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    parser.add_argument("--samples", type=int, help="Per-task prefix for smoke tests")
    parser.add_argument(
        "--generate-lists",
        action="store_true",
        help="Also decode four numbers without reference inputs",
    )
    parser.add_argument(
        "--separator",
        action="store_true",
        help="Replay original batches and change only the first list separator",
    )
    args = parser.parse_args()
    if args.generate_lists and args.separator:
        parser.error("Use separate output directories for teacher and separator trials")
    if (
        args.adapter not in ("hysparse2", "hysparse2-loom")
        or len(set(args.lengths)) != len(args.lengths)
        or (args.samples is not None and args.samples < 1)
    ):
        parser.error(
            "Choose the original HySparse2 or Loom, distinct lengths and positive sample count"
        )
    run_distributed(args, evaluate)


if __name__ == "__main__":
    main()
