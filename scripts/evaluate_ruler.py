"""Greedy distributed RULER v1 evaluation on a shared filesystem."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import ruler
from evaluation.adapters import ADAPTERS, HYSPARSE_ADAPTERS
from evaluation.batching import atomic_json, atomic_text, run_batches
from evaluation.generation import generate
from evaluation.runtime import add_runtime_args, prepare_output, run_distributed
from scripts.prepare_data import EOS, load_tokenizer, sha256
from scripts.train import git_info, log_event


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8, help="Maximum prompts per rank")
    parser.add_argument(
        "--max-gap", type=int, default=32, help="Maximum prompt length spread per batch"
    )
    parser.add_argument("--lengths", nargs="+", type=int, help="Default: all prepared lengths")
    parser.add_argument(
        "--tasks", nargs="+", choices=list(ruler.BUDGETS), help="Default: all tasks"
    )
    parser.add_argument(
        "--cuda-graph", action="store_true", help="Capture a static decoder per batch"
    )
    parser.add_argument(
        "--triton-ports", action="store_true", help="Fuse Loom BF16 inference ports"
    )
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed batches")
    args = parser.parse_args(argv)
    if args.tasks and len(set(args.tasks)) != len(args.tasks):
        parser.error("Use distinct RULER tasks")
    if args.cuda_graph and args.device != "cuda":
        parser.error("--cuda-graph requires CUDA")
    if args.cuda_graph and args.adapter not in HYSPARSE_ADAPTERS:
        parser.error("The static KV decoder requires a HySparse2 adapter")
    if args.triton_ports and (
        args.adapter != "hysparse2-loom" or args.device != "cuda" or args.precision == "fp32"
    ):
        parser.error("--triton-ports requires hysparse2-loom on BF16 CUDA")
    if args.batch_size <= 0 or args.max_gap < 0:
        parser.error("Require positive batch size and nonnegative max-gap")
    return args


def predict(adapter, tokenizer, batch, device, bf16, cuda_graph=False):
    prompts = [tokenizer.encode(x.prompt, add_special_tokens=False).ids for x in batch]
    if [len(p) for p in prompts] != [x.inputs for x in batch]:
        raise ValueError("Encoded prompt length disagrees with prepared data")
    completions = generate(
        adapter, prompts, batch[0].budget, device, eos=EOS, bf16=bf16, cuda_graph=cuda_graph
    )
    rows = []
    for x, c in zip(batch, completions, strict=True):
        text = tokenizer.decode(c.tokens, skip_special_tokens=False)
        rows.append(
            {
                "task": x.task,
                "index": x.index,
                "input_tokens": x.inputs,
                "generated_tokens": len(c.tokens),
                "finish_reason": c.finish_reason,
                "prediction": text,
                "score": ruler.match(x.task, text, x.references),
            }
        )
    return rows


def score_length(args, adapter, tokenizer, manifest, length, device, rank, world):
    directory = args.output_dir / str(length)
    directory.mkdir(exist_ok=True)
    examples = ruler.load_examples(args.data_dir, manifest, length, args.tasks)
    groups = list(ruler.batches(examples, args.batch_size, args.max_gap))

    result = run_batches(
        directory,
        groups,
        device,
        rank,
        world,
        args.resume,
        lambda batch: predict(
            adapter, tokenizer, batch, device, args.precision == "bf16", args.cuda_graph
        ),
        ruler.read_part,
    )
    if rank != 0:
        return None
    rows, stats = result
    expected = {(x.task, x.index) for x in examples}
    if (
        len(rows) != len(expected)
        or {(r["task"], r["index"]) for r in rows} != expected
        or sum(r["examples"] for r in stats) != len(expected)
    ):
        raise RuntimeError("RULER prediction coverage mismatch")
    rows.sort(key=lambda r: (r["task"], r["index"]))
    predictions = directory / "predictions.jsonl"
    atomic_text(predictions, "".join(json.dumps(r) + "\n" for r in rows))
    result = {
        "length": length,
        **ruler.summarize(rows, args.tasks),
        "batches": len(groups),
        "predictions_sha256": sha256(predictions),
        "ranks": stats,
        "elapsed_seconds": max(s["seconds"] for s in stats),
    }
    atomic_json(directory / "summary.json", result)
    log_event(args.output_dir, "length_complete", **result)
    return result


def evaluate(args, device, rank, world):
    out = args.output_dir
    if not args.resume:
        prepare_output(out, rank)
    manifest = ruler.load_manifest(args.data_dir)
    lengths = args.lengths or manifest["lengths"]
    if len(set(lengths)) != len(lengths) or not set(lengths) <= set(manifest["lengths"]):
        raise ValueError("Use distinct lengths present in the manifest")
    tokenizer = load_tokenizer(args.data_dir / "tokenizer.json")
    adapter = ADAPTERS[args.adapter](args.checkpoint, device)
    if args.triton_ports:
        adapter.model.model.triton_ports = True
    if rank == 0:
        config = {
            "git": git_info(),
            "adapter": args.adapter,
            "checkpoint_step": adapter.step,
            "checkpoint_sha256": sha256(args.checkpoint),
            "training_length": adapter.seq_len,
            "manifest_sha256": sha256(args.data_dir / "manifest.json"),
            "upstream": manifest["upstream"],
            "seed": manifest["seed"],
            "samples": manifest["samples"],
            "lengths": lengths,
            "protocol": "base",
            "decoding": "greedy",
            "cuda_graph": args.cuda_graph,
            "eos": EOS,
            "budgets": ruler.BUDGETS,
            "device": device.type,
            "world_size": world,
            "precision": args.precision,
            "torch_version": str(torch.__version__),
            "batch_size": args.batch_size,
            "max_gap": args.max_gap,
        }
        if args.tasks:
            config["tasks"] = args.tasks
            config["budgets"] = {task: ruler.BUDGETS[task] for task in args.tasks}
        if args.triton_ports:
            config["triton_ports"] = True
        path = out / "config.json"
        if args.resume:
            if json.loads(path.read_text()) != config:
                raise ValueError("Resume configuration, code or input mismatch")
        else:
            atomic_json(path, config)
        log_event(out, "resume" if args.resume else "start", **config)
    if world > 1:
        dist.barrier()
    results = []
    for length in lengths:
        if rank == 0:
            log_event(out, "length_start", length=length)
        result = score_length(args, adapter, tokenizer, manifest, length, device, rank, world)
        if rank == 0:
            results.append(result)
            atomic_json(out / "results.json", {"config": config, "results": results})
    if rank == 0:
        log_event(out, "complete", examples=sum(r["examples"] for r in results))


def main(argv=None):
    run_distributed(parse_args(argv), evaluate)


if __name__ == "__main__":
    main()
