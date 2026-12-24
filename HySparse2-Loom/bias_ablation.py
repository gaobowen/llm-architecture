"""Paired, disposable Loom continuations. Only write metrics, never model or optimizer state."""

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from HySparse2.optim import WSD, build_optimizers
from scripts.architectures import ARCHITECTURES
from scripts.prepare_data import sha256
from scripts.train import LoomBiasClip, git_info, restore_checkpoint, train_step, validate
from scripts.training_data import BatchLayout, Corpus

BIAS = "model.embed_write.up.bias"


def freeze_at_zero(model):
    # Do this after restoring AdamW's original parameter ordering, before DDP.
    # grad=None also prevents the saved AdamW momentum from moving the bias.
    p = model.get_parameter(BIAS)
    p.requires_grad_(False)
    p.grad = None
    p.zero_()


def gradient_stats(model, norm, clip, bias_clip=None):
    """Recover individual norms using the actual scaling for each group."""
    if bias_clip is None:
        scale = min(1.0, clip / (norm + 1e-6))
        clipping = {"clip_multiplier": scale}
    else:
        clipping = bias_clip.metrics()
        scale = clipping["other_clip_multiplier"]
    named = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    norms = torch.stack([g.norm() for g in named.values()]).double().cpu().tolist()
    values = {k: n / scale for k, n in zip(named, norms, strict=True)}
    if bias_clip is not None:
        values[BIAS] = clipping["embed_address_bias_grad_norm"]
    if not math.isclose(math.hypot(*values.values()), norm, rel_tol=2e-5, abs_tol=1e-7):
        raise RuntimeError("Gradient buffers changed during optimizer updates")
    bias_norm = values.get(BIAS, 0.0)
    return {
        "grad_norm": norm,
        **clipping,
        "bias_grad_norm": bias_norm,
        "other_norm": math.hypot(*(v for k, v in values.items() if k != BIAS)),
        "up_weight_norm": values["model.embed_write.up.weight"],
        "down_weight_norm": values["model.embed_write.down.weight"],
        "largest": dict(sorted(values.items(), key=lambda item: -item[1])[:5]),
    }


def branch(path, config, corpus, count, frozen, device, rank, log):
    layout = BatchLayout(**config["layout"])
    schedule = WSD(**config["wsd"])
    cfg, cls = ARCHITECTURES["hysparse2-loom"]
    raw = cls(cfg(**config["model"])).to(device)
    optimizers = build_optimizers(raw)
    start = restore_checkpoint(path, config, raw, optimizers)
    if count < 1 or start + count > schedule.total_steps:
        raise ValueError("Invalid continuation length")
    if frozen:
        freeze_at_zero(raw)
    bias_clip = None
    if not frozen and "loom_embed_bias_clip" in config:
        bias_clip = LoomBiasClip(raw, config["loom_embed_bias_clip"], config["grad_clip"])
    bias = raw.get_parameter(BIAS)
    cuda = device.type == "cuda"
    bf16 = config["precision"] == "bf16"
    world = layout.world_size
    model = raw
    if world > 1:
        model = DDP(raw, device_ids=[device.index] if cuda else None, gradient_as_bucket_view=True)
        dist.barrier()
    prefix = {"checkpoint_step": start, "arm": "zero" if frozen else "control"}

    def evaluate(step):
        val = validate(raw, corpus, layout, config["eval_batches"], device, rank, bf16)
        log(
            **prefix,
            event="validation",
            step=step,
            val_loss=val,
            bias_l2=bias.detach().norm().item(),
        )

    evaluate(start)
    for offset in range(1, count + 1):
        step = start + offset
        lr = schedule.lr_at(step)
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        loss, norm = train_step(
            model,
            optimizers,
            lr,
            config["grad_clip"],
            corpus,
            layout,
            step,
            device,
            rank,
            bf16,
            bias_clip=bias_clip,
        )
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - begin
        peak = torch.cuda.max_memory_allocated(device) if cuda else 0
        stats = torch.tensor([loss.item(), elapsed, peak], device=device, dtype=torch.float64)
        parts = [torch.empty_like(stats) for _ in range(world)]
        if world > 1:
            dist.all_gather(parts, stats)
        else:
            parts = [stats]
        if frozen and (bias.grad is not None or torch.count_nonzero(bias).item()):
            raise RuntimeError("Frozen address bias was modified")
        if rank == 0:
            totals = torch.stack(parts).cpu()
            log(
                **prefix,
                event="train",
                step=step,
                lr=lr,
                loss=totals[:, 0].mean().item(),
                tokens_per_second=layout.tokens_per_step / totals[:, 1].max().item(),
                peak_bytes_per_rank=totals[:, 2].long().tolist(),
                bias_l2_after_step=bias.detach().norm().item(),
                **gradient_stats(raw, norm.item(), config["grad_clip"], bias_clip),
            )
        if count > 1 and offset in (1, 5, 10, count):
            evaluate(step)


def experiment(paths, data_dir, output, steps, device, rank, world):
    corpus = Corpus.open(data_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)

    def log(**values):
        if rank == 0:
            line = json.dumps(values, allow_nan=False)
            print(line, flush=True)
            with (output / "metrics.jsonl").open("a") as f:
                f.write(line + "\n")

    for path in paths:
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        c, step = state["config"], state["step"]
        del state
        layout = BatchLayout(**c["layout"])
        if (
            c.get("architecture") != "hysparse2-loom"
            or c["manifest_sha256"] != corpus.manifest_sha256
            or c["device"] != device.type
            or layout.world_size != world
            or c["eval_batches"] < 1
            or layout.tokens_per_step != c["tokens_per_step"]
        ):
            raise ValueError("Expected matching Loom checkpoint, corpus, devices and validation")
        count = steps if path == paths[-1] else 1
        if rank == 0:
            log(
                event="checkpoint",
                step=step,
                checkpoint_sha256=sha256(path),
                git=git_info(),
                layout=c["layout"],
                precision=c["precision"],
                wsd=c["wsd"],
                clip=c["grad_clip"],
                manifest_sha256=corpus.manifest_sha256,
                val_tokens=c["eval_batches"] * layout.tokens_per_microstep,
                updates_per_arm=count,
            )
        for frozen in (False, True):
            branch(path, c, corpus, count, frozen, device, rank, log)
            if world > 1:
                dist.barrier()
            # Release DDP reference cycles before constructing the next independent model.
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--steps", type=int, default=1, help="Updates per arm on the last checkpoint only"
    )
    args = parser.parse_args()
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        experiment(args.checkpoints, args.data_dir, args.output, args.steps, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
