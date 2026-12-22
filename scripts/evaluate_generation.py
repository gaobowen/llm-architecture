"""Generate one greedy completion per GSM8K, HumanEval+ and MBPP+ problem."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import evalplus, gsm8k
from evaluation.adapters import ADAPTERS
from evaluation.batching import atomic_json, atomic_text, batches, run_batches
from evaluation.generation import generate
from evaluation.runtime import add_runtime_args, prepare_output, run_distributed
from scripts.prepare_benchmarks import EXPECTED, SOURCES, fetch
from scripts.prepare_data import EOS, TOKENIZER_SHA256, load_tokenizer, sha256
from scripts.train import git_info, log_event

FILES = {"gsm8k": "gsm8k-test.jsonl", **evalplus.FILES}
STOPS = {"gsm8k": gsm8k.STOPS, **evalplus.STOPS}


@dataclass
class Prompt:
    task_id: str
    ids: list[int]
    prompt_sha256: str
    target: str | None
    budget: int = 512

    @property
    def inputs(self):
        return len(self.ids)


def prompts(raw, task, tokenizer, context, *, indent=False):
    source = gsm8k.examples(raw) if task == "gsm8k" else evalplus.examples(raw, task, indent=indent)
    result = []
    for task_id, text, target in source:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        item = Prompt(task_id, ids, hashlib.sha256(text.encode()).hexdigest(), target)
        if not ids or item.inputs + item.budget > context:
            raise ValueError(f"{task_id} does not fit in {context} tokens")
        result.append(item)
    if len(result) != EXPECTED[FILES[task]] or len({item.task_id for item in result}) != len(
        result
    ):
        raise ValueError(f"Invalid task IDs or sample count for {task}")
    return result


def record(task, item, raw_text, count, reason):
    if (
        reason not in ("length", "eos")
        or not 0 <= count <= item.budget
        or ((count == item.budget) != (reason == "length"))
    ):
        raise ValueError("Bad token count or stop condition")
    # String boundaries can span subwords, so trim after decoding new tokens only.
    end = min((raw_text.index(s) for s in STOPS[task] if s in raw_text), default=len(raw_text))
    prediction = raw_text[:end]
    row = {
        "task_id": item.task_id,
        "prompt_sha256": item.prompt_sha256,
        "input_tokens": item.inputs,
        "generated_tokens": count,
        "finish_reason": reason,
        "raw_prediction": raw_text,
        "prediction": prediction,
    }
    if task == "gsm8k":
        row.update(gsm8k.score(prediction, item.target))
    return row


def read_part(task, path, batch):
    rows = list(map(json.loads, path.read_text().splitlines()))
    for item, row in zip(batch, rows, strict=True):
        if row != record(
            task, item, row["raw_prediction"], row["generated_tokens"], row["finish_reason"]
        ):
            raise ValueError(f"Inconsistent saved prediction in {path.name}")
    return rows


def evaluate_task(args, task, adapter, tokenizer, device, rank, world):
    folder = args.output_dir / task
    folder.mkdir(exist_ok=True)
    items = prompts(
        args.data_dir / "raw", task, tokenizer, adapter.seq_len, indent=args.humaneval_indent
    )
    groups = list(batches(items, args.batch_size, args.max_gap))

    def predict(batch):
        outputs = generate(
            adapter,
            [x.ids for x in batch],
            batch[0].budget,
            device,
            eos=EOS,
            bf16=args.precision == "bf16",
        )
        return [
            record(
                task,
                x,
                tokenizer.decode(c.tokens, skip_special_tokens=task != "gsm8k"),
                len(c.tokens),
                c.finish_reason,
            )
            for x, c in zip(batch, outputs, strict=True)
        ]

    result = run_batches(
        folder,
        groups,
        device,
        rank,
        world,
        args.resume,
        predict,
        lambda path, batch: read_part(task, path, batch),
    )
    if rank != 0:
        return
    rows, stats = result
    order = {item.task_id: i for i, item in enumerate(items)}
    rows.sort(key=lambda row: order[row["task_id"]])
    if [r["task_id"] for r in rows] != list(order):
        raise ValueError(f"Missing or repeated results for {task}")
    path = folder / "predictions.jsonl"
    atomic_text(path, "".join(json.dumps(row) + "\n" for row in rows))
    lengths = [x.inputs for x in items]
    summary = {
        "task": task,
        "examples": len(items),
        "batches": len(groups),
        "input_lengths": {"min": min(lengths), "median": median(lengths), "max": max(lengths)},
        "input_tokens": sum(lengths),
        "generated_tokens": sum(r["generated_tokens"] for r in rows),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
        "trimmed": sum(r["prediction"] != r["raw_prediction"] for r in rows),
        "empty": sum(not r["prediction"].strip() for r in rows),
        "predictions_sha256": sha256(path),
        "ranks": stats,
        "elapsed_seconds": max(s["seconds"] for s in stats),
    }
    if task == "gsm8k":
        summary.update(gsm8k.summarize(rows))
    atomic_json(folder / "summary.json", summary)
    log_event(args.output_dir, "generation_complete", **summary)
    return summary


def evaluate(args, device, rank, world):
    out = args.output_dir
    if not args.resume:
        prepare_output(out, rank)
    tokenizer = load_tokenizer(args.data_dir / "ruler" / "tokenizer.json")
    adapter = ADAPTERS[args.adapter](args.checkpoint, device)
    if rank == 0:
        files = [FILES[task] for task in args.tasks]
        if "gsm8k" in args.tasks:
            files.append("gsm8k-train.jsonl")
        for name in files:
            fetch(args.data_dir / "raw", name, offline=True)
        config = {
            "git": git_info(),
            "adapter": args.adapter,
            "checkpoint_step": adapter.step,
            "checkpoint_sha256": sha256(args.checkpoint),
            "training_length": adapter.seq_len,
            "tokenizer_sha256": TOKENIZER_SHA256,
            "tasks": args.tasks,
            "data_sha256": {k: SOURCES[k]["sha256"] for k in files},
            "protocol": "base",
            "humaneval_indent": args.humaneval_indent,
            "decoding": "greedy",
            "eos": EOS,
            "max_new_tokens": 512,
            "stop_strings": {k: list(STOPS[k]) for k in args.tasks},
            "gsm8k_train_indices": list(range(gsm8k.SHOTS)) if "gsm8k" in args.tasks else [],
            "device": device.type,
            "world_size": world,
            "precision": args.precision,
            "torch_version": str(torch.__version__),
            "batch_size": args.batch_size,
            "max_gap": args.max_gap,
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
        if rank == 0:
            log_event(out, "generation_start", task=task)
        result = evaluate_task(args, task, adapter, tokenizer, device, rank, world)
        if rank == 0:
            results.append(result)
            atomic_json(out / "results.json", {"config": config, "results": results})
    if rank == 0:
        log_event(out, "complete", examples=sum(r["examples"] for r in results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Benchmark root with raw/ and ruler/"
    )
    parser.add_argument("--tasks", nargs="+", choices=list(FILES), default=list(FILES))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-gap", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--humaneval-indent",
        action="store_true",
        help="Diagnostic only: prefill four spaces at the start of the function body",
    )
    args = parser.parse_args(argv)
    if args.humaneval_indent and args.tasks != ["humaneval"]:
        parser.error("Use --humaneval-indent only with --tasks humaneval in a separate run")
    if len(set(args.tasks)) != len(args.tasks) or args.batch_size <= 0 or args.max_gap < 0:
        parser.error("Require unique tasks, a positive batch size and nonnegative max-gap")
    run_distributed(args, evaluate)


if __name__ == "__main__":
    main()
