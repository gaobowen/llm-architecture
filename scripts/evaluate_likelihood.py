"""Distributed zero-shot multiple choice and full rolling PG-19 perplexity."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import choices, likelihood
from evaluation.adapters import ADAPTERS
from evaluation.batching import atomic_json, atomic_text, batches, run_batches
from evaluation.runtime import add_runtime_args, prepare_output, run_distributed
from scripts.prepare_data import EOS, TOKENIZER_SHA256, sha256
from scripts.prepare_likelihood import PG_WORDS, SOURCES
from scripts.train import git_info, log_event

TASKS = [*choices.TASKS, "pg19"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--lengths", nargs="+", type=int, default=[2048, 4096, 8192, 16384])
    parser.add_argument("--stride", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64, help="Options per GPU")
    parser.add_argument("--pg-batch-size", type=int, default=4, help="PG-19 windows per GPU")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.lengths)) != len(args.lengths):
        parser.error("Duplicate task or length")
    if min(args.batch_size, args.pg_batch_size, args.stride) < 1 or min(args.lengths) < args.stride:
        parser.error("Require positive batch sizes and 0 < stride <= each length")
    return args


def load_manifest(root, tasks):
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest["version"] != 1
        or manifest["tokenizer_sha256"] != TOKENIZER_SHA256
        or manifest["sources"] != SOURCES
        or len(manifest["books"]) != SOURCES["pg19"]["count"]
        or sum(b["words"] for b in manifest["books"]) != PG_WORDS
    ):
        raise ValueError("Unexpected sources, PG-19 split or tokenizer")
    for task in tasks:
        name = "pg19.bin" if task == "pg19" else task + ".jsonl"
        if sha256(root / name) != manifest["sha256"][name]:
            raise ValueError(f"Failed data integrity check: {name}")
    return manifest


def score_task(args, adapter, device, rank, world, manifest, task, length):
    name = f"pg19-{length}" if length else task
    directory = args.output_dir / name
    if rank == 0:
        directory.mkdir(exist_ok=args.resume)
        log_event(args.output_dir, "task_start", task=name)
    if length:
        tokens = np.memmap(args.data_dir / "pg19.bin", dtype="<u2", mode="r")
        windows = likelihood.book_windows(tokens, manifest["books"], length, args.stride, EOS)
        groups = list(batches(windows, args.pg_batch_size, args.stride))
    else:
        path = args.data_dir / (task + ".jsonl")
        questions = [json.loads(line) for line in path.read_text().splitlines()]
        if len(questions) != SOURCES[task]["count"]:
            raise ValueError(f"Unexpected question count: {task}")
        groups = list(batches(likelihood.choice_windows(questions), args.batch_size, 32))

    def predict(batch):
        return likelihood.predict(adapter, batch, device, args.precision == "bf16")

    output = run_batches(
        directory, groups, device, rank, world, args.resume, predict, likelihood.read_part
    )
    if rank != 0:
        return
    rows, ranks = output
    if length:
        metrics = likelihood.score_books(manifest["books"], rows)
        predictions = sorted(rows, key=lambda r: r["key"])
    else:
        predictions = likelihood.score_choices(questions, rows)
        metrics = choices.summarize(task, predictions)
    path = directory / "predictions.jsonl"
    atomic_text(path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in predictions))
    result = {
        "task": name,
        **metrics,
        "predictions_sha256": sha256(path),
        "seconds": max(r["seconds"] for r in ranks),
        "ranks": ranks,
    }
    log_event(args.output_dir, "task_complete", **result)
    return result


def evaluate(args, device, rank, world):
    out = args.output_dir
    if not args.resume:
        prepare_output(out, rank)
    manifest = load_manifest(args.data_dir, args.tasks)
    adapter = ADAPTERS[args.adapter](args.checkpoint, device)
    if rank == 0:
        config = {
            "git": git_info(),
            "adapter": args.adapter,
            "checkpoint_step": adapter.step,
            "checkpoint_sha256": sha256(args.checkpoint),
            "training_length": adapter.seq_len,
            "manifest_sha256": sha256(args.data_dir / "manifest.json"),
            "tokenizer_sha256": TOKENIZER_SHA256,
            "tasks": args.tasks,
            "lengths": args.lengths,
            "stride": args.stride,
            "book_start_token": EOS,
            "shots": 0,
            "device": device.type,
            "world_size": world,
            "precision": args.precision,
            "torch_version": str(torch.__version__),
            "batch_size": args.batch_size,
            "pg_batch_size": args.pg_batch_size,
        }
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
    for task in args.tasks:
        for length in args.lengths if task == "pg19" else [None]:
            result = score_task(args, adapter, device, rank, world, manifest, task, length)
            if rank == 0:
                results.append(result)
                atomic_json(out / "results.json", {"config": config, "results": results})
    if rank == 0:
        log_event(out, "complete", evaluations=len(results))


if __name__ == "__main__":
    run_distributed(parse_args(), evaluate)
