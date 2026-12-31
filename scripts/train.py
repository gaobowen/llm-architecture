"""Pretrain a registered model on a prepared SmolLM2 corpus, locally or under torchrun."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

if not __package__:  # Also allow python scripts/train.py from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from HySparse2.optim import WSD, build_optimizers
from scripts.architectures import ARCHITECTURES
from scripts.training_data import BatchLayout, Corpus


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--data-dir", type=Path, required=True, help="Directory with manifest.json and *.bin"
    )
    p.add_argument(
        "--output-dir", type=Path, required=True, help="Run directory for logs and latest.pt"
    )
    p.add_argument("--resume", action="store_true", help="Continue from output-dir/latest.pt")
    p.add_argument("--tiny", action="store_true", help="Use the small architecture for smoke tests")
    p.add_argument("--architecture", choices=ARCHITECTURES, default="hysparse2")
    p.add_argument(
        "--loom-embed-address-norm",
        action="store_true",
        help="RMS-normalize only the input to Loom's embedding write address projection",
    )
    p.add_argument("--residual-mode", choices=("mhc_identity", "mhc", "standard"))
    p.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument(
        "--precision", choices=("fp32", "bf16"), help="Default bf16 on CUDA, fp32 on CPU"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, help="Context length (2048, or 64 for tiny)")
    p.add_argument("--batch-size", type=int, default=1, help="Sequences per rank per microstep")
    p.add_argument("--grad-accum", type=int, default=1, help="Microsteps per optimizer step")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument(
        "--steps", type=int, help="Total optimizer steps (default one pass, full batches)"
    )
    budget.add_argument(
        "--train-tokens", type=int, help="Exact target count, divisible by global tokens/step"
    )
    p.add_argument(
        "--stop-after", type=int, help="Stop and save at this absolute step without changing WSD"
    )
    p.add_argument("--lr", type=float, default=1e-3, help="Shared base peak learning rate")
    p.add_argument("--warmup-steps", type=int, help="Linear warmup (default floor of 2%%)")
    p.add_argument("--decay-steps", type=int, help="Cosine decay (default floor of 20%%)")
    p.add_argument("--min-lr-ratio", type=float, default=0.1, help="Final LR / peak LR after decay")
    p.add_argument("--weight-decay", type=float, default=0.1, help="Muon weight decay")
    p.add_argument(
        "--grad-clip", type=float, default=1.0, help="Norm limit for all non-separated gradients"
    )
    p.add_argument(
        "--loom-embed-bias-clip",
        type=float,
        help="Clip Loom embed_write.up.bias separately at this L2 norm (default: shared clipping)",
    )
    p.add_argument(
        "--log-every", type=int, default=10, help="Training log interval in optimizer steps"
    )
    p.add_argument(
        "--eval-every", type=int, default=250, help="Validation interval in optimizer steps"
    )
    p.add_argument(
        "--eval-batches", type=int, default=8, help="Max validation batches per rank, 0 disables"
    )
    p.add_argument(
        "--save-every", type=int, default=250, help="Checkpoint interval in optimizer steps"
    )
    a = p.parse_args(argv)
    if a.loom_embed_address_norm and a.architecture != "hysparse2-loom":
        p.error("--loom-embed-address-norm requires --architecture hysparse2-loom")
    if a.architecture in ("hysparse2-loom", "hysparse2-gr") and a.residual_mode is not None:
        p.error(f"{a.architecture} defines its own connections. Omit --residual-mode.")
    if a.architecture == "hysparse2-hybrid-loom" and a.residual_mode == "standard":
        p.error("Hybrid Loom requires mHC outside the full and anchor layers.")
    if a.seq_len is None:
        a.seq_len = 64 if a.tiny else 2048
    if a.precision is None:
        a.precision = "bf16" if a.device == "cuda" else "fp32"
    for name in (
        "seq_len",
        "batch_size",
        "grad_accum",
        "steps",
        "train_tokens",
        "stop_after",
        "log_every",
        "eval_every",
        "save_every",
    ):
        value = getattr(a, name)
        if value is not None and value <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if a.eval_batches < 0:
        p.error("--eval-batches must be nonnegative")
    if not math.isfinite(a.weight_decay) or a.weight_decay < 0:
        p.error("--weight-decay must be finite and nonnegative")
    if not math.isfinite(a.grad_clip) or a.grad_clip <= 0:
        p.error("--grad-clip must be finite and positive")
    if a.loom_embed_bias_clip is not None:
        if a.architecture != "hysparse2-loom":
            p.error("--loom-embed-bias-clip requires --architecture hysparse2-loom")
        if not math.isfinite(a.loom_embed_bias_clip) or a.loom_embed_bias_clip <= 0:
            p.error("--loom-embed-bias-clip must be finite and positive")
    return a


def plan(args, corpus: Corpus, layout: BatchLayout) -> tuple[WSD, int]:
    per_step = layout.tokens_per_step
    available = (len(corpus.train) - 1) // per_step
    if args.train_tokens is not None:
        if args.train_tokens % per_step:
            raise ValueError(f"--train-tokens must be a multiple of {per_step} targets per step")
        steps = args.train_tokens // per_step
    else:
        steps = args.steps if args.steps is not None else available
    if not 1 <= steps <= available:
        raise ValueError(f"train.bin supports {max(0, available)} full steps of {per_step} targets")
    if args.stop_after is not None and args.stop_after > steps:
        raise ValueError("--stop-after exceeds the planned training budget")
    schedule = WSD(
        total_steps=steps,
        warmup_steps=args.warmup_steps if args.warmup_steps is not None else steps // 50,
        decay_steps=args.decay_steps if args.decay_steps is not None else steps // 5,
        peak_lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
    )
    eval_batches = min(args.eval_batches, (len(corpus.val) - 1) // layout.tokens_per_microstep)
    if args.eval_batches and eval_batches < 1:
        raise ValueError(
            "val.bin too small for a global batch, use --eval-batches 0 to skip validation"
        )
    return schedule, max(0, eval_batches)


def git_info():
    def git(*args):
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def log_event(directory: Path, event: str, **values):
    line = json.dumps({"event": event, **values}, allow_nan=False)
    print(line, flush=True)
    with (directory / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_checkpoint(path, config, step, model, optimizers):
    muon, adamw = optimizers
    state = {
        "config": config,
        "step": step,
        "model": model.state_dict(),
        "muon": muon.state_dict(),
        "adamw": adamw.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
    }
    temp = path.with_suffix(".tmp.pt")
    torch.save(state, temp)
    temp.replace(path)


def restore_checkpoint(path, config, model, optimizers):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    # Earlier resumes shared config with Optimizer.defaults. Loading the optimizer
    # added this implicit PyTorch default to subsequent Muon checkpoints.
    saved_muon = state["config"]["muon"]
    if "differentiable" not in config["muon"] and saved_muon.get("differentiable") is False:
        del saved_muon["differentiable"]
    if state["config"] != config:
        raise ValueError(
            "Checkpoint configuration or data manifest changed. Use the original run settings."
        )
    model.load_state_dict(state["model"])
    muon, adamw = optimizers
    muon.load_state_dict(state["muon"])
    adamw.load_state_dict(state["adamw"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"]


def batch_loss(model, batch, bf16):
    inputs, targets = batch
    with torch.autocast(inputs.device.type, dtype=torch.bfloat16, enabled=bf16):
        # The targets already have a one-token offset. Model labels would shift again.
        logits = model(inputs).logits
        return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())


@torch.no_grad()
def validate(model, corpus, layout, batches, device, rank, bf16):
    model.eval()
    total = torch.zeros((), device=device)
    for i in range(batches):
        total += batch_loss(model, layout.batch(corpus.val, i, rank, device), bf16)
    if layout.world_size > 1:
        dist.all_reduce(total)
    model.train()
    return total.item() / (layout.world_size * batches)


class LoomBiasClip:
    """Clip the initial write address bias and its complement once each, after DDP sync."""

    def __init__(self, raw_model, bias_limit, other_limit):
        self.bias = raw_model.model.embed_write.up.bias
        self.others = [p for p in raw_model.parameters() if p is not self.bias]
        self.bias_limit = bias_limit
        self.other_limit = other_limit

    def clip_(self):
        if self.bias.grad is None:
            raise RuntimeError("Missing gradient for model.embed_write.up.bias")
        self.bias_norm = torch.nn.utils.clip_grad_norm_(
            self.bias, self.bias_limit, error_if_nonfinite=True
        )
        self.other_norm = torch.nn.utils.clip_grad_norm_(
            self.others, self.other_limit, error_if_nonfinite=True
        )
        # The logged global norm must still include the bias, before either limit.
        return torch.hypot(self.bias_norm, self.other_norm)

    def metrics(self):
        bias, other = self.bias_norm.item(), self.other_norm.item()
        return separate_clip_metrics(bias, other, self.bias_limit, self.other_limit)


def separate_clip_metrics(bias, other, bias_limit, other_limit):
    bias_scale = min(1.0, bias_limit / (bias + 1e-6))
    other_scale = min(1.0, other_limit / (other + 1e-6))
    return {
        "embed_address_bias_grad_norm": bias,
        "other_grad_norm": other,
        "embed_address_bias_clip_multiplier": bias_scale,
        "other_clip_multiplier": other_scale,
        "post_clip_grad_norm": math.hypot(bias * bias_scale, other * other_scale),
    }


def train_step(
    model, optimizers, lr, clip, corpus, layout, step, device, rank, bf16, *, bias_clip=None
):
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    for micro in range(layout.grad_accum):
        index = (step - 1) * layout.grad_accum + micro
        batch = layout.batch(corpus.train, index, rank, device)
        sync = layout.world_size == 1 or micro == layout.grad_accum - 1
        with nullcontext() if sync else model.no_sync():
            loss = batch_loss(model, batch, bf16) / layout.grad_accum
            loss.backward()
        loss_sum += loss.detach()
    if bias_clip is None:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    else:
        norm = bias_clip.clip_()
    for optimizer in optimizers:
        optimizer.step()
    return loss_sum, norm


def train(args, device, rank, world_size):
    corpus = Corpus.open(args.data_dir)
    layout = BatchLayout(args.batch_size, args.seq_len, world_size, args.grad_accum)
    schedule, eval_batches = plan(args, corpus, layout)
    end = args.stop_after or schedule.total_steps
    config_cls, model_cls = ARCHITECTURES[args.architecture]
    cfg = config_cls.tiny() if args.tiny else config_cls()
    if args.loom_embed_address_norm:
        cfg = replace(cfg, embed_address_norm=True)
    if args.residual_mode is not None:
        cfg = replace(cfg, residual_mode=args.residual_mode)
    output = args.output_dir
    checkpoint = output / "latest.pt"
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if not args.resume and any(output.iterdir()):
            raise FileExistsError(f"{output} is not empty. Choose a new run directory or --resume.")

    torch.manual_seed(args.seed)
    raw_model = model_cls(cfg).to(device)
    optimizers = build_optimizers(raw_model, args.lr, args.weight_decay)
    config = {
        "model": asdict(cfg),
        "layout": asdict(layout),
        "tokens_per_step": layout.tokens_per_step,
        "wsd": asdict(schedule),
        # Keep the run configuration independent of load_state_dict mutations.
        "muon": optimizers[0].defaults.copy(),
        "adamw": optimizers[1].defaults.copy(),
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "device": device.type,
        "precision": args.precision,
        "manifest_sha256": corpus.manifest_sha256,
        "eval_batches": eval_batches,
    }
    # Preserve the original HySparse2 checkpoint schema for exact resumption.
    if args.architecture != "hysparse2":
        config["architecture"] = args.architecture
    if args.architecture == "hysparse2-loom" and not cfg.embed_address_norm:
        # Legacy Loom checkpoints predate this option. Keep strict resume checks.
        config["model"].pop("embed_address_norm")
    bias_clip = None
    if args.loom_embed_bias_clip is not None:
        config["loom_embed_bias_clip"] = args.loom_embed_bias_clip
        bias_clip = LoomBiasClip(raw_model, args.loom_embed_bias_clip, args.grad_clip)
    completed = 0
    if args.resume:
        completed = restore_checkpoint(checkpoint, config, raw_model, optimizers)
        if completed >= end:
            raise ValueError(f"Checkpoint already reached step {completed}. No steps left to run.")
    if rank == 0:
        info = git_info()
        if not args.resume:
            (output / "config.json").write_text(
                json.dumps({**config, "git": info}, indent=2) + "\n", encoding="utf-8"
            )
        log_event(
            output,
            "resume" if args.resume else "start",
            step=completed,
            git=info,
            architecture=args.architecture,
            parameters=sum(p.numel() for p in raw_model.parameters()),
            steps=schedule.total_steps,
            tokens_per_step=layout.tokens_per_step,
            train_tokens=schedule.total_steps * layout.tokens_per_step,
            val_tokens=eval_batches * layout.tokens_per_microstep,
        )

    cuda = device.type == "cuda"
    bf16 = args.precision == "bf16"
    model = raw_model
    if world_size > 1:
        model = DDP(
            raw_model, device_ids=[device.index] if cuda else None, gradient_as_bucket_view=True
        )
        dist.barrier()

    peak = 0
    loss_sum = torch.zeros((), device=device)
    last_log = completed
    for step in range(completed + 1, end + 1):
        if step == last_log + 1:
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            begin = time.perf_counter()
        lr = schedule.lr_at(step)
        loss, norm = train_step(
            model,
            optimizers,
            lr,
            args.grad_clip,
            corpus,
            layout,
            step,
            device,
            rank,
            bf16,
            bias_clip=bias_clip,
        )
        loss_sum += loss
        evaluate = eval_batches and (step % args.eval_every == 0 or step == end)
        save = step % args.save_every == 0 or step == end
        if step == 1 or step % args.log_every == 0 or evaluate or save:
            # End the measurement before validation and checkpoint I/O.
            if cuda:
                torch.cuda.synchronize(device)
                peak = max(peak, torch.cuda.max_memory_allocated(device))
            elapsed = time.perf_counter() - begin
            count = step - last_log
            stats = torch.tensor(
                [loss_sum.item() / count, elapsed, peak], device=device, dtype=torch.float64
            )
            if world_size > 1:
                gathered = [torch.empty_like(stats) for _ in range(world_size)]
                dist.all_gather(gathered, stats)
                stats = torch.stack(gathered)
            else:
                stats = stats.unsqueeze(0)
            if rank == 0:
                peaks = stats[:, 2].long().tolist()
                grad_norm = norm.item()
                extra = {}
                if bias_clip is not None:
                    extra = bias_clip.metrics()
                elif args.architecture == "hysparse2-loom":
                    # Both optimizers leave the uniformly clipped .grad buffers intact.
                    factor = min(1.0, args.grad_clip / (grad_norm + 1e-6))
                    bias_grad = raw_model.model.embed_write.up.bias.grad.norm().item() / factor
                    extra["embed_address_bias_grad_norm"] = bias_grad
                if "embed_address_bias_grad_norm" in extra:
                    bias_grad = extra["embed_address_bias_grad_norm"]
                    extra["embed_address_bias_fraction"] = (
                        (bias_grad / grad_norm) ** 2 if grad_norm else 0.0
                    )
                log_event(
                    output,
                    "train",
                    step=step,
                    tokens=step * layout.tokens_per_step,
                    lr=lr,
                    loss=stats[:, 0].mean().item(),
                    grad_norm=grad_norm,
                    tokens_per_second=count * layout.tokens_per_step / stats[:, 1].max().item(),
                    peak_bytes_per_rank=peaks if cuda else None,
                    max_peak_bytes=max(peaks) if cuda else None,
                    **extra,
                )
            last_log = step
            loss_sum.zero_()
        if evaluate:
            val_loss = validate(raw_model, corpus, layout, eval_batches, device, rank, bf16)
            if rank == 0:
                log_event(output, "validation", step=step, val_loss=val_loss)
        if save:
            if rank == 0:
                save_checkpoint(checkpoint, config, step, raw_model, optimizers)
                log_event(output, "checkpoint", step=step, file=checkpoint.name)
            if world_size > 1:
                dist.barrier()


def main(argv=None):
    args = parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is unavailable on this GPU. Use --precision fp32.")
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(args, device, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
