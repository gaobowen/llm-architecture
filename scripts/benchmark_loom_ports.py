"""Compare native and Triton Loom ports on a single checkpoint with P0 and P2 enabled."""

import gc
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.runtime import run_distributed
from HySparse2.decode import StaticDecoder
from scripts.benchmark_decode import (
    evaluate,
    global_median,
    parse_args,
    prefill,
    summarize_trials,
    sync,
    tensors,
    trial,
)

MODES = ("native", "triton")


def compare(reference, actual):
    """Compare the actual dtype and shape. Avoid expanding all of a long cache to FP32."""
    count = different = elements = 0
    delta = 0.0
    for a, b in zip(reference, actual, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Shape or dtype mismatch")
        elements += a.numel()
        if not torch.equal(a, b):
            different += 1
            count += int((a != b).sum())
            delta = max((a.float() - b.float()).abs().max().item(), delta)
    return {
        "tensors": len(reference),
        "elements": elements,
        "unequal_tensors": different,
        "unequal_elements": count,
        "max_delta": delta,
    }


def dynamic(adapter, prefix, token, steps):
    sync(True)
    cache = prefix
    for i in range(steps):
        logits, cache = adapter.decode(token, cache)
        token = logits.argmax(-1, keepdim=True)
        if not i:
            start = sync()
    return (sync() - start) * 1000 / (steps - 1)


def capture_logits(decoder, token, steps, forced=None):
    # Graph output storage is reused. Copy every vocabulary vector before replay.
    outputs = []
    for i in range(steps):
        logits = decoder.decode(token)
        outputs.append(logits.clone())
        token = logits.argmax(-1, keepdim=True) if forced is None else forced[:, i : i + 1]
    result = torch.stack(outputs, dim=1)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite next-token logits")
    return result.cpu()


def measure(adapter, prompts, args, mode):
    # Keep only CPU snapshots between modes. In particular, never time a mode
    # with the other graph's private memory pool or its static cache resident.
    gc.collect()
    torch.cuda.empty_cache()
    adapter.model.model.triton_ports = mode == "triton"
    batch, length = prompts.shape
    micro = min(batch, args.prefill_token_limit // length)
    prefix = prefill(adapter, prompts, micro)
    saved = [t.cpu() for t in tensors(prefix)]
    last = prompts[:, -1:]
    dynamic(adapter, prefix, last, args.steps)
    eager = [dynamic(adapter, prefix, last, args.steps) for _ in range(args.repeats)]
    start = sync(True)
    torch.cuda.reset_peak_memory_stats()
    decoder = StaticDecoder(adapter.model, prefix, length - 1 + args.steps)
    setup_ms = (sync() - start) * 1000
    setup_bytes = torch.cuda.max_memory_allocated()
    del prefix
    logits = capture_logits(decoder, last, args.steps)
    torch.cuda.empty_cache()
    _, ids = trial(adapter, prompts, micro, decoder, args.steps)
    if not torch.equal(logits.argmax(-1), ids.cpu()):
        raise ValueError("Reset changed the greedy output")
    trials = []
    for _ in range(args.repeats):
        stats, tokens = trial(adapter, prompts, micro, decoder, args.steps)
        if not torch.equal(tokens, ids):
            raise ValueError("Repeated generation changed the greedy output")
        trials.append(stats)
    return (
        {
            "trials": trials,
            "dynamic_ms": eager,
            "setup_ms": setup_ms,
            "setup_bytes": setup_bytes,
            "static_bytes": decoder.cache_bytes,
        },
        saved,
        logits,
    )


def bench(adapter, prompts, args):
    results = {}
    # Balance order across batch sizes. Ranks always run the same path together.
    first, second = MODES if args.batch_sizes.index(prompts.size(0)) % 2 == 0 else MODES[::-1]
    results["first"] = first
    results[first], a, x = measure(adapter, prompts, args, first)
    results[second], b, y = measure(adapter, prompts, args, second)
    results["cache"] = compare(a, b)
    del a, b
    native, fused = (x, y) if first == "native" else (y, x)
    native_ids = native.argmax(-1)
    changed = native_ids != fused.argmax(-1)
    results["changed_sequences"] = int(changed.any(dim=1).sum())
    results["changed_tokens"] = int(changed.sum())
    results["free_logits"] = compare([native], [fused])
    if results["changed_sequences"]:
        # Replay native choices to separate independent rounding differences
        # from downstream divergence after a different token has been selected.
        adapter.model.model.triton_ports = True
        micro = min(prompts.size(0), args.prefill_token_limit // prompts.size(1))
        prefix = prefill(adapter, prompts, micro)
        decoder = StaticDecoder(adapter.model, prefix, prefix.length + args.steps)
        fused = capture_logits(decoder, prompts[:, -1:], args.steps, native_ids.to(prompts.device))
    results["same_history_logits"] = compare([native], [fused])
    results["changed_top1"] = int((native_ids != fused.argmax(-1)).sum())
    adapter.model.model.triton_ports = False
    return results


def summarize(ranks, batch, length):
    summary = {"first": ranks[0]["first"]}
    for mode in MODES:
        data = [r[mode] for r in ranks]
        stats = summarize_trials([r["trials"] for r in data], batch, length)
        stats["dynamic_ms"] = global_median([r["dynamic_ms"] for r in data])
        for k in ("setup_ms", "setup_bytes", "static_bytes"):
            stats[k] = max(r[k] for r in data)
        summary[mode] = stats
    for field in ("cache", "free_logits", "same_history_logits"):
        summary[field] = {
            k: (max if k == "max_delta" else sum)(r[field][k] for r in ranks)
            for k in ranks[0][field]
        }
    for key in ("changed_sequences", "changed_tokens", "changed_top1"):
        summary[key] = sum(r[key] for r in ranks)
    return summary


def main(args, device, rank, world):
    import triton

    evaluate(
        args,
        device,
        rank,
        world,
        benchmark=bench,
        aggregate=summarize,
        metadata={"triton_version": str(triton.__version__), "ports": list(MODES)},
    )


if __name__ == "__main__":
    run_distributed(parse_args(loom_only=True), main)
