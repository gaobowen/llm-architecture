"""Measure the slow readout on a checkpoint's fixed training-validation prefix."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.adapters import ADAPTERS
from scripts.train import validate
from scripts.training_data import BatchLayout, Corpus

ARCH = "qwen3.8-integral-mhc"


def readout_probe(model, evaluate):
    """Run both passes through the same operator. Restore every hook on exit."""
    blocks = {
        i: layer.attn.integration
        for i, layer in enumerate(model.model.layers, 1)
        if getattr(layer.attn, "integration", None) is not None
    }
    if not blocks:
        raise ValueError("Expected Integral DeltaNet readouts")
    stats = torch.zeros(len(blocks), 4, dtype=torch.float64, device=next(model.parameters()).device)

    def record(total):
        def hook(module, args, logits):
            # Both raw logits encode the slow fraction, 1 - gamma or lambda.
            value = logits.sigmoid()
            total[0].add_(value.sum(dtype=torch.float64))
            total[1].add_(value.numel())

        return hook

    with ExitStack() as hooks:
        for row, block in zip(stats, blocks.values(), strict=True):
            hooks.enter_context(block.gamma.register_forward_hook(record(row[:2])))
            hooks.enter_context(block.lam.register_forward_hook(record(row[2:])))
        normal = evaluate()
    with ExitStack() as hooks:
        for block in blocks.values():
            # gamma = sigmoid(-logit). A value of one reads only the active state.
            hooks.enter_context(
                block.gamma.register_forward_hook(
                    lambda module, args, logits: torch.full_like(logits, -torch.inf)
                )
            )
        fast = evaluate()
    if dist.is_initialized():
        dist.all_reduce(stats)
    if not (stats[:, 1::2] > 0).all():
        raise RuntimeError("Missing gate observations")
    means = (stats[:, ::2] / stats[:, 1::2]).tolist()
    return {
        "loss": normal,
        "fast_only_loss": fast,
        "fast_only_minus_normal": fast - normal,
        "gate_means": [
            {"layer": i, "slow_read": mix, "integration_rate": rate}
            for i, (mix, rate) in zip(blocks, means, strict=True)
        ],
    }


def resegment(original, length):
    """Keep the exact same contiguous targets on each rank and microstep."""
    tokens = original.batch_size * original.seq_len
    if length <= 0 or tokens % length:
        raise ValueError("Each length must divide the original per-rank token count")
    return BatchLayout(tokens // length, length, original.world_size, original.grad_accum)


@torch.no_grad()
def run(args, device, rank, world):
    adapter = ADAPTERS[ARCH](args.checkpoint, device)
    meta = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)["config"]
    original = BatchLayout(**meta["layout"])
    corpus = Corpus.open(args.data_dir)
    if original.world_size != world or adapter.manifest_sha256 != corpus.manifest_sha256:
        raise ValueError("Use the training world size and validation dataset")
    baseline = None
    if args.baseline_checkpoint:
        baseline = ADAPTERS["qwen3.8-mhc"](args.baseline_checkpoint, device)
        for key in ("manifest_sha256", "step", "seq_len", "batch_size", "prefix_tokens"):
            if getattr(adapter, key) != getattr(baseline, key):
                raise ValueError(f"Checkpoint mismatch for {key}")
    result = {
        "step": adapter.step,
        "validation_tokens": adapter.prefix_tokens,
        "manifest_sha256": corpus.manifest_sha256,
        "precision": meta["precision"],
        "by_length": {},
    }
    for length in args.lengths or [original.seq_len]:
        layout = resegment(original, length)

        def evaluate(model=adapter.model, layout=layout):
            return validate(
                model,
                corpus,
                layout,
                meta["eval_batches"],
                device,
                rank,
                meta["precision"] == "bf16",
            )

        row = readout_probe(adapter.model, evaluate)
        if baseline:
            row["baseline_loss"] = evaluate(baseline.model)
        result["by_length"][length] = row
        if rank == 0:
            print(f"length {length} loss {row['loss']:.7f} fast only {row['fast_only_loss']:.7f}")
    if rank == 0:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        run(args, device, dist.get_rank(), dist.get_world_size())
    finally:
        dist.destroy_process_group()
