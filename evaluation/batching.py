"""Length bucketing, data-parallel scheduling and restartable prediction files."""

import json
import time


def batches(rows, batch_size, max_gap):
    """Sort once globally, then shard whole batches. A short tail is never duplicated."""
    batch = []
    for row in sorted(rows, key=lambda r: (r.budget, r.inputs)):
        if batch and (
            len(batch) == batch_size
            or row.budget != batch[0].budget
            or row.inputs - batch[0].inputs > max_gap
        ):
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def atomic_text(path, text):
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def atomic_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run_batches(directory, groups, device, rank, world, resume, predict, read_part):
    """Save one part per batch and return verified rows and per-rank counters on rank zero."""
    import torch
    import torch.distributed as dist

    # Interleave the expensive batches across ranks, retaining stable file IDs on restart.
    def steps(batch):
        return batch[0].budget + batch[-1].inputs - batch[0].inputs

    jobs = sorted(enumerate(groups), key=lambda item: steps(item[1]), reverse=True)[rank::world]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()
    start = time.perf_counter()
    processed = reused = 0
    for i, (number, batch) in enumerate(jobs, 1):
        part = directory / f"part-{number:05d}.jsonl"
        if resume and part.exists():
            read_part(part, batch)
            reused += len(batch)
        else:
            rows = predict(batch)
            atomic_text(part, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        processed += len(batch)
        atomic_json(
            directory / f"rank-{rank}.json",
            {
                "done": i,
                "batches": len(jobs),
                "examples": processed,
                "reused": reused,
                "elapsed_seconds": time.perf_counter() - start,
            },
        )
    local = {
        "seconds": time.perf_counter() - start,
        "examples": processed,
        "reused": reused,
        "peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    stats = [local]
    if world > 1:
        stats = [None] * world
        dist.all_gather_object(stats, local)
    if rank != 0:
        return None
    rows = []
    for i, batch in enumerate(groups):
        rows.extend(read_part(directory / f"part-{i:05d}.jsonl", batch))
    if len(rows) != sum(len(group) for group in groups) or len(rows) != sum(
        rank_stats["examples"] for rank_stats in stats
    ):
        raise ValueError("Inconsistent distributed prediction counts")
    return rows, stats
