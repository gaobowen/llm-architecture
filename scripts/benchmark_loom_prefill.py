"""Pair the original full-forward Loom prefill with attention-only query trimming."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.adapters import ADAPTERS
from evaluation.batching import atomic_json
from evaluation.perplexity import ValidationSet
from evaluation.runtime import prepare_output, run_distributed
from scripts.prepare_data import sha256
from scripts.train import git_info, log_event

MODES = ("reference", "p0")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[2048, 4096, 8192, 16384])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args(argv)
    if min(args.lengths) < 2 or min(args.batch_sizes) < 1:
        parser.error("Expected lengths >= 2 and positive per-GPU batch sizes")
    if args.repeats < 2 or args.repeats % 2:
        parser.error("Use a positive even number of repeats to balance execution order")
    args.device = "cuda"
    args.precision = "bf16"
    return args


def prefill(adapter, prefix, mode):
    if mode == "reference":
        # Same full backbone call as LoomModel.prefill before P0, without LM head.
        return adapter.model.model(prefix, use_cache=True)[1]
    return adapter.prefill(prefix)


def cache_tensors(cache):
    return [t for pair in (*cache.self_kv, *cache.cross_kv) for t in pair] + list(cache.previous)


def check_pair(adapter, prompts):
    caches = [prefill(adapter, prompts[:, :-1], mode) for mode in MODES]
    a, b = map(cache_tensors, caches)
    diffs = sum(not torch.equal(x, y) for x, y in zip(a, b, strict=True))
    logits = [adapter.decode(prompts[:, -1:], c)[0] for c in caches]
    if not all(torch.isfinite(x).all() for x in logits):
        raise ValueError("Non-finite first-token logits")
    return {
        "tensors": len(a),
        "unequal_tensors": diffs,
        "max_logit_delta": (logits[0].float() - logits[1].float()).abs().max().item(),
        "changed_tokens": int((logits[0].argmax(-1) != logits[1].argmax(-1)).sum()),
    }


def measure(adapter, prompts, mode):
    # Synchronize outside the timed interval. Release all previous trial outputs
    # before resetting the peak. No tokenization, disk I/O or network in TTFT.
    if dist.is_initialized():
        dist.barrier()
    device = prompts.device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    cache = prefill(adapter, prompts[:, :-1], mode)
    torch.cuda.synchronize(device)
    ready = time.perf_counter()
    peak = torch.cuda.max_memory_allocated(device)
    logits, _ = adapter.decode(prompts[:, -1:], cache)
    logits.argmax(-1)
    torch.cuda.synchronize(device)
    end = time.perf_counter()
    return {
        "prefill_ms": (ready - start) * 1000,
        "ttft_ms": (end - start) * 1000,
        "prefill_peak_bytes": peak,
        "peak_bytes": torch.cuda.max_memory_allocated(device),
    }


def summarize(ranks, mode, length, batch):
    by_rank = [r[mode] for r in ranks]
    rounds = list(zip(*by_rank, strict=True))
    # All ranks start together. A global batch is ready at its slowest rank.
    pre = [max(t["prefill_ms"] for t in row) for row in rounds]
    first = [max(t["ttft_ms"] for t in row) for row in rounds]
    tokens = len(ranks) * batch * (length - 1)
    return {
        "prefill_ms": statistics.median(pre),
        "tokens_per_second": tokens * 1000 / statistics.median(pre),
        "ttft_ms": statistics.median(first),
        "ttft_rank_median_ms": statistics.median(t["ttft_ms"] for row in rounds for t in row),
        "prefill_peak_bytes_per_rank": [max(t["prefill_peak_bytes"] for t in r) for r in by_rank],
        "peak_bytes_per_rank": [max(t["peak_bytes"] for t in r) for r in by_rank],
    }


@torch.inference_mode()
def evaluate(args, device, rank, world):
    prepare_output(args.output_dir, rank)
    adapter = ADAPTERS["hysparse2-loom"](args.checkpoint, device)
    data = ValidationSet.open(args.data_dir, adapter.manifest_sha256)
    if world * max(args.batch_sizes) * max(args.lengths) > len(data.tokens):
        raise ValueError("Not enough validation tokens")
    if rank == 0:
        config = {
            "git": git_info(),
            "checkpoint_sha256": sha256(args.checkpoint),
            "checkpoint_step": adapter.step,
            "manifest_sha256": adapter.manifest_sha256,
            "world_size": world,
            "gpu": torch.cuda.get_device_name(device),
            "torch_version": str(torch.__version__),
            "precision": args.precision,
            "lengths": args.lengths,
            "batch_sizes": args.batch_sizes,
            "repeats": args.repeats,
        }
        log_event(args.output_dir, "start", **config)
        results = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for length in args.lengths:
            for batch in args.batch_sizes:
                # Each rank owns disjoint consecutive spans. Both modes and all
                # trials see the same unpadded, already device-resident prompts.
                n = length * batch
                ids = data.tokens[rank * n : (rank + 1) * n].astype(np.int64)
                prompts = torch.from_numpy(ids).reshape(batch, length).to(device)
                record = {"check": check_pair(adapter, prompts), "reference": [], "p0": []}
                for i in range(args.repeats):
                    for mode in MODES if i % 2 == 0 else reversed(MODES):
                        record[mode].append(measure(adapter, prompts, mode))
                ranks = [record] if world == 1 else [None] * world
                if world > 1:
                    dist.all_gather_object(ranks, record)
                if rank == 0:
                    summary = {m: summarize(ranks, m, length, batch) for m in MODES}
                    result = dict(length=length, batch_size=batch, **summary)
                    log_event(args.output_dir, "group_complete", **result)
                    results.append(dict(**result, ranks=ranks))
                    atomic_json(
                        args.output_dir / "results.json", {"config": config, "results": results}
                    )


if __name__ == "__main__":
    run_distributed(parse_args(), evaluate)
