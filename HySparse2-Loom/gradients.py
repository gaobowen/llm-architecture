"""Read-only CPU replay of a Loom update. No optimizer steps, checkpoint writes or CUDA calls."""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from HySparse2 import attention
from HySparse2.optim import build_optimizers
from scripts.architectures import ARCHITECTURES
from scripts.prepare_data import sha256
from scripts.train import batch_loss, git_info, separate_clip_metrics
from scripts.training_data import Corpus

ports = import_module("HySparse2-Loom.ports")
Layer = import_module("HySparse2-Loom.model").Layer
BIAS = "model.embed_write.up.bias"


def masked_chunk(q, k, v, indices, sink):
    """Same unique positions and sink as selected_attention, without CPU gather backward.

    Only one query tile is materialized. Float reduction order differs from gathered KV.
    """
    b, t, h, d = q.shape
    length = k.shape[1]
    mask = torch.zeros(b, t, length + 1, dtype=torch.bool, device=q.device)
    mask.scatter_(2, indices.masked_fill(indices < 0, length), True)
    logits = (q.flatten(1, 2).bmm(k.transpose(-1, -2)) * d**-0.5).view(b, t, h, length)
    logits = logits.masked_fill(~mask[:, :, :length].unsqueeze(2), -torch.inf)
    bias = sink.to(logits.dtype).view(1, 1, h, 1).expand(b, t, h, 1)
    weights = torch.cat((logits, bias), -1).softmax(-1, dtype=torch.float32)[..., :-1].to(v.dtype)
    return weights.flatten(1, 2).bmm(v).view(b, t, h, d)


def square(x):
    return x.detach().float().norm().item() ** 2


class Trace:
    """Collect activation statistics and tokenwise gradient energies, never token content."""

    def __init__(self):
        self.sums = defaultdict(float)
        self.pending = None

    def watch(self, name, x):
        self.sums[name + ".square"] += square(x)
        self.sums[name + ".count"] += x.numel()

        def track(g):
            self.sums[name + ".grad2"] += square(g)

        x.register_hook(track)

    def capture(self, model, stack):
        def address(name):
            def hook(module, inputs, out):
                self.watch(name + ".features", inputs[0])
                self.watch(name + ".raw", out)
                self.pending = name, out.data_ptr()

            return hook

        def streams(name):
            def hook(module, inputs):
                x, memory = inputs[0]
                self.watch(name + ".x", x)
                self.watch(name + ".memory", memory)

            return hook

        original = ports.unit

        def normalized(x, dimensions, eps):
            y = original(x, dimensions, eps)
            if self.pending is not None:
                name, ptr = self.pending
                if ptr != x.data_ptr() or dimensions != 1:
                    raise RuntimeError("Unexpected address normalization order")
                self.watch(name + ".unit", y)
                self.pending = None
            return y

        for name, module in model.named_modules():
            if isinstance(module, (ports.Read, ports.Write)):
                stack.enter_context(module.up.register_forward_hook(address(name)))
            if isinstance(module, Layer):
                stack.enter_context(module.register_forward_pre_hook(streams(name)))
        stack.enter_context(patch.object(ports, "unit", normalized))

    def report(self, world):
        names = sorted(self.sums)
        values = torch.tensor([self.sums[k] for k in names], dtype=torch.float64)
        if world > 1:
            dist.all_reduce(values)
        totals = dict(zip(names, values.tolist(), strict=True))
        result = {}
        for key in names:
            if key.endswith(".count"):
                name = key.removesuffix(".count")
                result[name] = {
                    "rms": math.sqrt(totals[name + ".square"] / totals[key]),
                    "grad_l2": math.sqrt(totals.get(name + ".grad2", 0)),
                }
        return result


def layers(model):
    result = {
        "model.embed_tokens": "embedding",
        "model.embed_write": "embedding",
        "model.embed_proj": "embedding",
        "model.norm": "readout",
        "lm_head": "readout",
    }
    for name, module in model.named_modules():
        if isinstance(module, Layer):
            result[name] = name.removeprefix("model.")
    return result


def category(name):
    chunks = name.split(".")
    if "shift" in chunks:
        return "shift_gate"
    if any(k in chunks for k in ("embed_write", "read", "bridge", "ffn_write", "attn_write")):
        if any(k in chunks for k in ("dynamic_gate", "static_gate", "gate")):
            return "port_gate"
        if chunks[-1] in ("static", "qk_scale", "vo_scale"):
            return "static_and_scales"
        if name == BIAS:
            return "embedding_address_bias"
        return "port_projection"
    return "backbone"


def decompose(model, optimizer_state, clip):
    """Attribute the norm of the averaged gradient, not the average of local norms."""
    names = {p: n for n, p in model.named_parameters()}
    muon, adam = build_optimizers(model)
    matrices = set(muon.param_groups[0]["params"])
    prefixes = layers(model)
    params = {}
    by_layer = defaultdict(float)
    by_group = defaultdict(float)
    for p, n in names.items():
        if p.grad is None:
            raise ValueError(f"Missing gradient: {n}")
        prefix = next(k for k in prefixes if n.startswith(k + "."))
        layer = prefixes[prefix]
        optimizer = "muon" if p in matrices else "adamw"
        energy = square(p.grad)
        params[n] = {
            "layer": layer,
            "optimizer": optimizer,
            "category": category(n),
            "elements": p.numel(),
            "param_norm": math.sqrt(square(p)),
            "grad_norm": math.sqrt(energy),
        }
        by_layer[layer] += energy
        by_group[category(n) + "." + optimizer] += energy
    total = math.fsum(by_layer.values())
    if not math.isfinite(total) or not total > 0:
        raise ValueError("Nonfinite or zero gradient")
    for row in params.values():
        row["fraction"] = row["grad_norm"] ** 2 / total

    def groups(mapping):
        return {k: {"norm": math.sqrt(v), "fraction": v / total} for k, v in mapping.items()}

    # The AdamW second moment tracks the actual *clipped* gradient, independently
    # of the CPU replay. Check parameter order, state shapes and update count.
    saved = optimizer_state["adamw"]
    group = saved["param_groups"][0]
    beta = group["betas"][1]
    step = optimizer_state["step"]
    for p, index in zip(adam.param_groups[0]["params"], group["params"], strict=True):
        state = saved["state"][index]
        if int(state["step"]) != step or state["exp_avg_sq"].shape != p.shape:
            raise ValueError("AdamW state layout differs from the model")
        params[names[p]]["clipped_ema_energy"] = state["exp_avg_sq"].sum(
            dtype=torch.float64
        ).item() / (1 - beta**step)
    other = math.sqrt(math.fsum(r["grad_norm"] ** 2 for k, r in params.items() if k != BIAS))
    bias_limit = optimizer_state.get("config", {}).get("loom_embed_bias_clip")
    if bias_limit is None:
        clipping = {"clip_multiplier": min(1.0, clip / (math.sqrt(total) + 1e-6))}
    else:
        clipping = separate_clip_metrics(params[BIAS]["grad_norm"], other, bias_limit, clip)
        clipping["loom_embed_bias_clip"] = bias_limit
    return {
        "global_norm": math.sqrt(total),
        **clipping,
        "excluding_address_bias_norm": other,
        "layers": groups(by_layer),
        "groups": groups(by_group),
        "parameters": params,
    }


def replay(model, data, count, bf16, rank, world, masked):
    """Sum disjoint sequence gradients weighted by 1 / global sequence count."""
    if count < world or len(data) != count:
        raise ValueError("Expected a complete collection of equal-length sequences")
    trace = Trace()
    model.zero_grad(set_to_none=True)
    loss_sum = 0.0
    local_count = 0
    started = time.monotonic()
    with ExitStack() as stack:
        if masked:
            stack.enter_context(patch.object(attention, "_selected_chunk", masked_chunk))
        trace.capture(model, stack)
        for i in range(rank, count, world):
            tokens = data[i : i + 1]
            loss = batch_loss(model, (tokens[:, :-1], tokens[:, 1:]), bf16)
            (loss / count).backward()
            loss_sum += loss.item()
            local_count += 1
            if rank == 0:
                print(
                    f"rank 0: {local_count}/{len(range(rank, count, world))} after {time.monotonic() - started:.1f}s",
                    flush=True,
                )
    values = torch.tensor([loss_sum, local_count], dtype=torch.float64)
    if world > 1:
        dist.all_reduce(values)
        for p in model.parameters():
            dist.reduce(p.grad, dst=0)
    if values[1].item() != count:
        raise RuntimeError("Inconsistent sequence counts")
    return values[0].item() / count, trace.report(world)


def main(args):
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    if args.bind:
        cores = sorted(os.sched_getaffinity(0))
        width = len(cores) // world
        if width < 1:
            raise ValueError("Insufficient CPU cores")
        os.sched_setaffinity(0, cores[rank * width : (rank + 1) * width])
        torch.set_num_threads(width)
    if world > 1:
        dist.init_process_group("gloo")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    c = state["config"]
    if c.get("architecture") != "hysparse2-loom":
        raise ValueError("Expected a HySparse2-Loom checkpoint")
    config_cls, cls = ARCHITECTURES[c["architecture"]]
    cfg = config_cls(**c["model"])
    with torch.device("meta"):
        model = cls(cfg)
    model.load_state_dict(state["model"], assign=True, strict=True)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    model.train()
    corpus = Corpus.open(args.data_dir)
    if corpus.manifest_sha256 != c["manifest_sha256"]:
        raise ValueError("Checkpoint/data mismatch")
    step = args.data_step if args.data_step is not None else state["step"] + 1
    length = c["layout"]["seq_len"]
    full = c["tokens_per_step"] // length
    count = args.sequences if args.sequences is not None else full
    offset = (step - 1) * c["tokens_per_step"]
    if not 1 <= count <= full or step < 1 or offset + length * count >= len(corpus.train):
        raise ValueError("Invalid replay range")
    packed = torch.from_numpy(corpus.train[offset : offset + length * count + 1].astype("int64"))
    batches = packed.unfold(0, length + 1, length)
    loss, activations = replay(
        model, batches, count, c["precision"] == "bf16", rank, world, args.masked_cpu
    )
    if rank == 0:
        result = decompose(model, state, c["grad_clip"])
        result.update(
            activations=activations,
            loss=loss,
            checkpoint_step=state["step"],
            data_step=step,
            sequence_length=length,
            sequences=count,
            targets=count * length,
            workers=world,
            precision=c["precision"],
            clip=c["grad_clip"],
            beta2=c["adamw"]["betas"][1],
            checkpoint_sha256=sha256(args.checkpoint),
            manifest_sha256=corpus.manifest_sha256,
            git=git_info(),
            masked_cpu=args.masked_cpu,
            torch_version=str(torch.__version__),
        )
        text = json.dumps(result, indent=2, allow_nan=False)
        with args.output.open("x") as f:
            f.write(text + "\n")
        print("Done", loss, result["global_norm"], result["parameters"][BIAS], flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--data-step", type=int, help="Default: update immediately after the checkpoint"
    )
    parser.add_argument(
        "--sequences", type=int, help="Default: all sequences in the original global update"
    )
    parser.add_argument(
        "--masked-cpu",
        action="store_true",
        help="Evaluate the same sparse positions via masked CPU tiles",
    )
    parser.add_argument(
        "--bind", action="store_true", help="Partition the available CPU affinity among local ranks"
    )
    main(parser.parse_args())
