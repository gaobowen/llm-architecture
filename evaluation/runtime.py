"""Shared torchrun setup for checkpoint evaluations."""

import os
from pathlib import Path

import torch
import torch.distributed as dist

from evaluation.adapters import ADAPTERS


def add_runtime_args(parser, *, adapters=ADAPTERS):
    parser.add_argument("--adapter", choices=adapters, default="hysparse2")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--precision", choices=("fp32", "bf16"))


def prepare_output(output, rank):
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(f"Use an empty evaluation directory: {output}")


def run_distributed(args, evaluate):
    if args.precision is None:
        args.precision = "bf16" if args.device == "cuda" else "fp32"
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
