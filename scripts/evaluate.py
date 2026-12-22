"""Evaluate full and per-source validation perplexity on one device or with torchrun."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.adapters import ADAPTERS
from evaluation.perplexity import ValidationSet, accumulate, batch_nll, summarize
from scripts.prepare_data import SOURCES, sha256
from scripts.train import git_info, log_event


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", choices=ADAPTERS, default="hysparse2")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, help="Sequences per rank, defaults to training")
    parser.add_argument("--log-every", type=int, default=100, help="Global batches per log entry")
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--precision", choices=("fp32", "bf16"))
    args = parser.parse_args(argv)
    if args.log_every < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("--log-every and --batch-size must be positive")
    if args.precision is None:
        args.precision = "bf16" if args.device == "cuda" else "fp32"
    return args


def evaluate(args, device, rank, world_size):
    output = args.output_dir
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(f"Use an empty evaluation directory: {output}")

    adapter = ADAPTERS[args.adapter](args.checkpoint, device)
    data = ValidationSet.open(args.data_dir, adapter.manifest_sha256)
    batch_size = args.batch_size or adapter.batch_size
    local = adapter.seq_len * batch_size
    stride = local * world_size
    total = len(data.tokens) - 1
    batches = math.ceil(total / stride)
    if rank == 0:
        config = {
            "git": git_info(),
            "adapter": args.adapter,
            "checkpoint_sha256": sha256(args.checkpoint),
            "checkpoint_step": adapter.step,
            "manifest_sha256": adapter.manifest_sha256,
            "torch_version": str(torch.__version__),
            "device": device.type,
            "precision": args.precision,
            "seq_len": adapter.seq_len,
            "batch_size": batch_size,
            "world_size": world_size,
            "targets": total,
            "batches": batches,
            "prefix_targets": adapter.prefix_tokens,
        }
        log_event(output, "start", **config)

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if world_size > 1:
        dist.barrier()
    started = time.perf_counter()
    stats = np.zeros((len(SOURCES) + 1, 2), dtype=np.float64)
    for i in range(batches):
        # Ranks without targets in the final batch still enter the same collectives.
        start = i * stride + rank * local
        stop = min(start + local, total)
        if start < stop:
            losses = batch_nll(
                adapter,
                data.tokens[start : stop + 1],
                adapter.seq_len,
                device,
                args.precision == "bf16",
            )
            accumulate(
                stats, losses, data.target_sources(start, stop), adapter.prefix_tokens - start
            )

        processed = min((i + 1) * stride, total)
        prefix_done = i * stride < adapter.prefix_tokens <= processed
        if prefix_done or (i + 1) % args.log_every == 0 or i + 1 == batches:
            # Reduce a copy: the next log event must still start with rank-local totals.
            merged = torch.tensor(stats, device=device)
            if world_size > 1:
                dist.all_reduce(merged)
            combined = merged.cpu().numpy()
            result = summarize(combined)
            prefix_count = result["training_prefix"]["tokens"]
            if result["overall"]["tokens"] != processed or prefix_count != min(
                processed, adapter.prefix_tokens
            ):
                raise RuntimeError("Global target coverage mismatch")
            if rank == 0:
                log_event(
                    output,
                    "progress",
                    batch=i + 1,
                    **result["overall"],
                    tokens_per_second=processed / (time.perf_counter() - started),
                    prefix_loss=result["training_prefix"]["loss"] if prefix_done else None,
                )

    if not np.array_equal(combined[:-1, 0], data.target_counts):
        raise RuntimeError("Per-source counts do not match the validation index")
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if cuda else 0
    local_stats = torch.tensor(
        [elapsed, peak, stats[:-1, 0].sum()], device=device, dtype=torch.float64
    )
    ranks = [local_stats]
    if world_size > 1:
        ranks = [torch.empty_like(local_stats) for _ in range(world_size)]
        dist.all_gather(ranks, local_stats)
    if rank == 0:
        seconds, memory, counts = torch.stack(ranks).T.tolist()
        result.update(
            config=config,
            elapsed_seconds=max(seconds),
            tokens_per_second=total / max(seconds),
            tokens_per_rank=list(map(int, counts)),
            peak_bytes_per_rank=list(map(int, memory)) if cuda else None,
        )
        temp = output / "results.tmp"
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(output / "results.json")
        log_event(output, "complete", **result)


def main(argv=None):
    args = parse_args(argv)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(args.device)
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support BF16. Use --precision fp32.")
    if world_size > 1:
        dist.init_process_group(
            "nccl" if args.device == "cuda" else "gloo",
            device_id=device if args.device == "cuda" else None,
        )
    try:
        evaluate(args, device, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
