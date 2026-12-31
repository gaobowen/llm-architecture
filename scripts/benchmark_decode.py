"""Measure real continuous greedy decoding, including graph reuse and cache initialization."""

import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.adapters import HYSPARSE_ADAPTERS
from evaluation.batching import atomic_json
from evaluation.perplexity import ValidationSet
from evaluation.runtime import prepare_output, run_distributed
from HySparse2.decode import StaticDecoder
from scripts.prepare_data import sha256
from scripts.train import git_info, log_event


def parse_args(argv=None, *, loom_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    if loom_only:
        parser.set_defaults(adapter="hysparse2-loom")
    else:
        parser.add_argument("--adapter", choices=HYSPARSE_ADAPTERS, required=True)
    for name in ("checkpoint", "data-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[2048, 16384])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--prefill-token-limit", type=int, default=131072)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if min(args.lengths) < 2 or min(args.batch_sizes) < 1 or args.steps < 2 or args.repeats < 1:
        parser.error("Require length and steps >= 2, positive batches and repeats")
    if args.prefill_token_limit < max(args.lengths):
        parser.error("Prefill token limit must fit at least one prompt")
    args.device, args.precision = "cuda", "bf16"
    return args


def sync(barrier=False):
    if barrier and dist.is_initialized():
        dist.barrier()
    torch.cuda.synchronize()
    return time.perf_counter()


def prefill(adapter, prompts, micro):
    # Split across independent sequences, never split a prompt or repeat a cache.
    parts = [adapter.prefill(x[:, :-1]) for x in prompts.split(micro)]
    if len(parts) == 1:
        return parts[0]

    def combine(values):
        if isinstance(values[0], tuple):
            return tuple(combine(items) for items in zip(*values, strict=True))
        return torch.cat(values, dim=0)

    return type(parts[0])(**{k: combine([getattr(c, k) for c in parts]) for k in vars(parts[0])})


def tensors(cache):
    return [t for pair in (*cache.self_kv, *cache.cross_kv) for t in pair] + list(
        getattr(cache, "previous", ())
    )


def check_p1(adapter, prompts, prefix, repeats):
    """Former mHC prefill was the full self-decoder and the two bridges only."""
    times = []
    for i in range(repeats + 1):
        start = sync(True)
        _, own, cross = adapter.model.model._self_decode(prompts[:, :-1], None, True)
        if i:
            times.append((sync() - start) * 1000)
        else:
            reference = type(prefix)(own, cross)
            if any(
                not torch.equal(a, b)
                for a, b in zip(tensors(reference), tensors(prefix), strict=True)
            ):
                raise ValueError("P1 changed the prefix cache")
            del reference
        del _, own, cross
    return times


def trial(adapter, prompts, micro, decoder, steps):
    start = sync(True)
    torch.cuda.reset_peak_memory_stats()
    cache = prefill(adapter, prompts, micro)
    if decoder is not None:
        decoder.reset(cache)
        del cache
    ready = sync()
    pre_peak = torch.cuda.max_memory_allocated()
    token = prompts[:, -1:]
    generated = []
    for i in range(steps):
        if decoder is None:
            logits, cache = adapter.decode(token, cache)
        else:
            logits = decoder.decode(token)
        token = logits.argmax(-1, keepdim=True)
        generated.append(token)
        if i == 0:
            first = sync()
            first_peak = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
            torch.cuda.reset_peak_memory_stats()
    end = sync()
    return {
        "prefill_ms": (ready - start) * 1000,
        "ttft_ms": (first - start) * 1000,
        "tpot_ms": (end - first) * 1000 / (steps - 1),
        "total_ms": (end - start) * 1000,
        "prefill_bytes": pre_peak,
        "first_bytes": first_peak,
        "decode_bytes": torch.cuda.max_memory_allocated(),
        "reserved_bytes": max(reserved, torch.cuda.max_memory_reserved()),
    }, torch.cat(generated, 1)


def check_decode(adapter, prefix, decoder, prompts, steps):
    # Feed identical inputs to avoid counting a single early fork as many independent errors.
    y = prompts[:, -1:]
    control = StaticDecoder(adapter.model, prefix, decoder.capacity, cuda_graph=False)
    for _ in range(min(steps, 3)):
        logits = decoder.decode(y)
        if not torch.equal(logits, control.decode(y)):
            raise ValueError("Capture changed static-cache logits")
        y = logits.argmax(-1, keepdim=True)
    del control
    decoder.reset(prefix)
    y = prompts[:, -1:]
    cache = prefix
    expected, deltas, changed = [], [], []
    for _ in range(steps):
        ref, cache = adapter.decode(y, cache)
        graph = decoder.decode(y)
        y = ref.argmax(-1, keepdim=True)
        expected.append(y)
        deltas.append((ref.float() - graph.float()).abs().amax())
        changed.append((y[:, 0] != graph.argmax(-1)).sum())
    delta = torch.stack(deltas)
    if not torch.isfinite(delta).all():
        raise ValueError("Non-finite logits")
    return torch.cat(expected, 1), {
        "max_logit_delta": delta.max().item(),
        "changed_top1": int(torch.stack(changed).sum()),
        "first_logit_delta": delta[0].item(),
        "changed_first": int(changed[0]),
    }


def bench(adapter, prompts, args):
    gc.collect()
    torch.cuda.empty_cache()
    batch, length = prompts.shape
    micro = min(args.prefill_token_limit // length, batch)
    prefix = prefill(adapter, prompts, micro)
    record = {"eager": [], "graph": []}
    if args.adapter == "hysparse2" and batch <= 4:
        record["before_p1_ms"] = check_p1(adapter, prompts, prefix, args.repeats)
    del prefix
    # Warm up every decode shape before timing. No graph is resident in eager trials.
    _, eager_ids = trial(adapter, prompts, micro, None, args.steps)
    for _ in range(args.repeats):
        row, ids = trial(adapter, prompts, micro, None, args.steps)
        if not torch.equal(ids, eager_ids):
            raise ValueError("Non-deterministic greedy baseline")
        record["eager"].append(row)
    torch.cuda.empty_cache()
    prefix = prefill(adapter, prompts, micro)
    start = sync(True)
    torch.cuda.reset_peak_memory_stats()
    decoder = StaticDecoder(adapter.model, prefix, length - 1 + args.steps)
    record["setup_ms"] = (sync() - start) * 1000
    record["setup_bytes"] = torch.cuda.max_memory_allocated()
    record["static_bytes"] = decoder.cache_bytes
    expected, record["check"] = check_decode(adapter, prefix, decoder, prompts, args.steps)
    if not torch.equal(expected, eager_ids):
        raise ValueError("Reference changed during capture")
    del prefix, expected
    torch.cuda.empty_cache()
    _, graph_ids = trial(adapter, prompts, micro, decoder, args.steps)
    record["check"]["changed_sequences"] = int((graph_ids != eager_ids).any(dim=1).sum())
    for _ in range(args.repeats):
        row, ids = trial(adapter, prompts, micro, decoder, args.steps)
        if not torch.equal(ids, graph_ids):
            raise ValueError("Graph replay changed greedy output after reset")
        record["graph"].append(row)
    return record


def global_median(rows):
    return statistics.median(max(row) for row in zip(*rows, strict=True))


def summarize_trials(rows, batch, length):
    stats = {}
    for name in rows[0][0]:
        values = [[t[name] for t in rank] for rank in rows]
        stats[name] = global_median(values) if name.endswith("_ms") else max(map(max, values))
    stats["prefill_tps"] = batch * len(rows) * (length - 1) * 1000 / stats["prefill_ms"]
    stats["decode_tps"] = batch * len(rows) * 1000 / stats["tpot_ms"]
    return stats


def summarize(ranks, batch, length):
    summary = {
        mode: summarize_trials([r[mode] for r in ranks], batch, length)
        for mode in ("eager", "graph")
    }
    if "before_p1_ms" in ranks[0]:
        summary["before_p1_ms"] = global_median([r["before_p1_ms"] for r in ranks])
    for key in ("setup_ms", "setup_bytes", "static_bytes"):
        summary[key] = max(r[key] for r in ranks)
    summary["check"] = {
        k: (sum if k.startswith("changed") else max)(r["check"][k] for r in ranks)
        for k in ranks[0]["check"]
    }
    return summary


@torch.inference_mode()
def evaluate(args, device, rank, world, *, benchmark=bench, aggregate=summarize, metadata=None):
    prepare_output(args.output_dir, rank)
    adapter = HYSPARSE_ADAPTERS[args.adapter](args.checkpoint, device)
    data = ValidationSet.open(args.data_dir, adapter.manifest_sha256)
    if max(args.lengths) * max(args.batch_sizes) * world > len(data.tokens):
        raise ValueError("Insufficient disjoint validation tokens")
    if rank == 0:
        config = {
            "git": git_info(),
            "adapter": args.adapter,
            "checkpoint_step": adapter.step,
            "checkpoint_sha256": sha256(args.checkpoint),
            "manifest_sha256": adapter.manifest_sha256,
            "world_size": world,
            "gpu": torch.cuda.get_device_name(device),
            "torch_version": str(torch.__version__),
            "precision": args.precision,
            "lengths": args.lengths,
            "batch_sizes": args.batch_sizes,
            "prefill_token_limit": args.prefill_token_limit,
            "steps": args.steps,
            "repeats": args.repeats,
        }
        config.update(metadata or {})
        log_event(args.output_dir, "start", **config)
        results = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for length in args.lengths:
            for batch in args.batch_sizes:
                n = batch * length
                sample = data.tokens[rank * n : (rank + 1) * n].astype(np.int64)
                prompts = torch.from_numpy(sample).reshape(batch, length).to(device)
                if rank == 0:
                    log_event(args.output_dir, "group_start", length=length, batch=batch)
                local = benchmark(adapter, prompts, args)
                ranks = [local] if world == 1 else [None] * world
                if world > 1:
                    dist.all_gather_object(ranks, local)
                if rank == 0:
                    result = dict(
                        length=length,
                        batch=batch,
                        micro=min(batch, args.prefill_token_limit // length),
                        **aggregate(ranks, batch, length),
                    )
                    log_event(args.output_dir, "group_complete", **result)
                    results.append(dict(**result, ranks=ranks))
                    atomic_json(
                        args.output_dir / "results.json", {"config": config, "results": results}
                    )


if __name__ == "__main__":
    run_distributed(parse_args(), evaluate)
