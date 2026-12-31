"""Evaluate long-gap MQAR accuracy and actual window-external anchor selections."""

import argparse
import json
import sys
import time
from itertools import batched
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.adapters import HYSPARSE_ADAPTERS
from evaluation.mqar import MQAR
from evaluation.runtime import add_runtime_args, prepare_output, run_distributed
from scripts.prepare_data import sha256
from scripts.train import git_info, log_event


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser, adapters=HYSPARSE_ADAPTERS)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--sequences", type=int, default=512, help="Global examples per length")
    parser.add_argument("--batch-size", type=int, default=2, help="Sequences per rank")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--forward-mode",
        choices=("full", "cached"),
        default="full",
        help="Run all layers on the full input or prefill a KV cache before the query suffix",
    )
    args = parser.parse_args(argv)
    if args.sequences < 1 or args.batch_size < 1 or len(set(args.lengths)) != len(args.lengths):
        parser.error("Require positive sequence and batch counts and distinct lengths")
    return args


def evaluate_length(task, adapter, args, device, rank, world_size):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if world_size > 1:
        dist.barrier()
    started = time.perf_counter()
    rows = []
    for indices in batched(range(rank, args.sequences, world_size), args.batch_size):
        tokens, positions = task.batch(indices, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            logits, selected = adapter.mqar(
                tokens, task.suffix, cached=args.forward_mode == "cached"
            )
        counts = task.score(tokens, positions, logits, selected)
        rows.extend({"id": i, **row} for i, row in zip(indices, counts, strict=True))
        del logits, selected
    local = (
        rows,
        time.perf_counter() - started,
        torch.cuda.max_memory_allocated(device) if cuda else None,
    )
    # Only gather compact per-sequence counts. No padding/duplication on uneven ranks.
    parts = [local]
    if world_size > 1:
        parts = [None] * world_size
        dist.all_gather_object(parts, local)
    if rank != 0:
        return
    rows = sorted((r for group, _, _ in parts for r in group), key=lambda row: row["id"])
    if [row["id"] for row in rows] != list(range(args.sequences)):
        raise RuntimeError("Incomplete or duplicate MQAR sequences")
    result = task.summarize(rows, adapter.model.config.num_cross_blocks)
    details = args.output_dir / f"sequences-{task.length}.jsonl"
    with details.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    result.update(
        elapsed_seconds=max(seconds for _, seconds, _ in parts),
        peak_bytes_per_rank=[peak for _, _, peak in parts] if cuda else None,
        sequences_per_rank=[len(group) for group, _, _ in parts],
        sequences_sha256=sha256(details),
    )
    log_event(args.output_dir, "length_complete", **result)
    return result


def evaluate(args, device, rank, world_size):
    prepare_output(args.output_dir, rank)
    adapter = HYSPARSE_ADAPTERS[args.adapter](args.checkpoint, device)
    cfg = adapter.model.config
    tasks = [
        MQAR(length, args.pairs, args.seed, cfg.vocab_size, cfg.window_size, cfg.top_k)
        for length in args.lengths
    ]
    if rank == 0:
        config = {
            "git": git_info(),
            "adapter": args.adapter,
            "checkpoint_sha256": sha256(args.checkpoint),
            "checkpoint_step": adapter.step,
            "training_length": adapter.seq_len,
            "device": device.type,
            "precision": args.precision,
            "forward_mode": args.forward_mode,
            "torch_version": str(torch.__version__),
            "numpy_version": np.__version__,
            "world_size": world_size,
            "batch_size": args.batch_size,
            "window": cfg.window_size,
            "top_k": cfg.top_k,
            "anchors": cfg.num_cross_blocks,
            "vocab_size": cfg.vocab_size,
            "first_token": tasks[0].first_token,
            "pairs": args.pairs,
            "seed": args.seed,
            "sequences": args.sequences,
            "lengths": args.lengths,
        }
        log_event(args.output_dir, "start", **config)
    results = []
    for task in tasks:
        if rank == 0:
            log_event(args.output_dir, "length_start", length=task.length)
        results.append(evaluate_length(task, adapter, args, device, rank, world_size))
    if rank == 0:
        output = {"config": config, "results": results}
        temp = args.output_dir / "results.tmp"
        temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.output_dir / "results.json")
        log_event(args.output_dir, "complete", queries=sum(r["queries"] for r in results))


def main(argv=None):
    run_distributed(parse_args(argv), evaluate)


if __name__ == "__main__":
    main()
