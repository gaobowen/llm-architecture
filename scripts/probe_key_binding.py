"""Controlled 16-way value ranking on matched query swaps for Qwen3.8 variants."""

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import key_binding as kb
from evaluation.adapters import ADAPTERS
from evaluation.batching import atomic_json, atomic_text, run_batches
from evaluation.ruler import load_manifest
from evaluation.runtime import add_runtime_args, prepare_output, run_distributed
from scripts.prepare_data import load_tokenizer, sha256
from scripts.train import git_info


def expand_cache(cache, count):
    """Branch only over candidate values, preserving all recurrent and full states."""

    def expand(item):
        if isinstance(item, tuple):
            return tuple(expand(x) for x in item)
        return item.repeat_interleave(count, dim=0)

    return replace(cache, layers=expand(cache.layers))


@torch.inference_mode()
def candidate_scores(model, prompts, candidates, bf16):
    """Score all numbers in document order, without access to the correct indices.

    prompts end in ':'. Each continuation starts with a space followed by the
    seven digits. The common space is teacher-forced, only the digits are scored.
    """
    batch, count, width = candidates.shape
    with torch.autocast(prompts.device.type, dtype=torch.bfloat16, enabled=bf16):
        cache = expand_cache(model.prefill(prompts), count)
        flat = candidates.reshape(batch * count, width)
        logits = model(flat[:, :-1], cache=cache).logits
    nll = F.cross_entropy(logits.float().flatten(0, 1), flat[:, 1:].flatten(), reduction="none")
    return -nll.reshape(batch, count, width - 1).sum(-1)


def predict(adapter, tokenizer, cases, device, bf16):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prompts, candidates = [], []
    colon = encode(":")
    for case in cases:
        kb.check_case(case, tokenizer)
        prompts.append(case.tokens + colon)
        choices = [encode(" " + value) for value in case.numbers]
        if any(len(ids) != 8 or ids[:1] != encode(" ") for ids in choices):
            raise ValueError("Expected a space and seven digits")
        candidates.append(choices)
    scores = candidate_scores(
        adapter.model,
        torch.tensor(prompts, device=device),
        torch.tensor(candidates, device=device),
        bf16,
    )
    return [
        {**case.metadata(), "logprobs": values}
        for case, values in zip(cases, scores.tolist(), strict=True)
    ]


def read_part(path, cases):
    rows = list(map(json.loads, path.read_text().splitlines()))
    for case, row in zip(cases, rows, strict=True):
        if any(row[k] != v for k, v in case.metadata().items()):
            raise ValueError("Mismatched query")
        if len(row["logprobs"]) != kb.VALUES or not all(math.isfinite(v) for v in row["logprobs"]):
            raise ValueError("Invalid candidate scores")
    return rows


def summarize(rows):
    """A pair is correct if its true query-to-value assignment beats the swap."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["pair"]].append(row)
    tasks = defaultdict(list)
    for (task, _), pair in groups.items():
        a, b = sorted(pair, key=lambda r: r["side"])
        if (
            (a["side"], b["side"]) != (0, 1)
            or a["wanted"] != b["alternate"]
            or b["wanted"] != a["alternate"]
        ):
            raise ValueError("Invalid query swap")
        margins, hits, other = [], [], []
        for item in (a, b):
            wanted, alternate, lp = item["wanted"], item["alternate"], item["logprobs"]
            n = len(wanted)
            top = set(sorted(range(kb.VALUES), key=lp.__getitem__, reverse=True)[:n])
            hits.append(len(top.intersection(wanted)) / n)
            other.append(len(top.intersection(alternate)) / n)
            margins.append(fmean(lp[i] for i in wanted) - fmean(lp[i] for i in alternate))
        margin = fmean(margins)
        tasks[task].append(
            {
                "recall_at_n": fmean(hits),
                "alternate_recall_at_n": fmean(other),
                "pair_accuracy": 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0,
                "margin_nats": margin,
                "chance_recall": n / kb.VALUES,
            }
        )
    return {
        task: {"pairs": len(pairs), **{k: fmean(p[k] for p in pairs) for k in pairs[0]}}
        for task, pairs in tasks.items()
    }


def evaluate(args, device, rank, world):
    if not args.resume:
        prepare_output(args.output_dir, rank)
    tokenizer = load_tokenizer(args.data_dir / "tokenizer.json")
    manifest = load_manifest(args.data_dir)
    passage, keys = kb.source(args.data_dir, manifest, tokenizer)
    adapter = ADAPTERS[args.adapter](args.checkpoint, device)
    config = {
        "git": git_info(),
        "adapter": args.adapter,
        "step": adapter.step,
        "manifest_sha256": sha256(args.data_dir / "manifest.json"),
        "seed": args.seed,
        "pairs_per_task": args.pairs,
        "lengths": args.lengths,
        "precision": args.precision,
        "world_size": world,
        "batch_size": args.batch_size,
        "candidates": kb.VALUES,
        "separator": ": ",
    }
    if rank == 0:
        config["checkpoint_sha256"] = sha256(args.checkpoint)
        path = args.output_dir / "config.json"
        if args.resume and json.loads(path.read_text()) != config:
            raise ValueError("Resume configuration, code or input mismatch")
        atomic_json(path, config)
    results = []
    for length in args.lengths:
        directory = args.output_dir / str(length)
        directory.mkdir(exist_ok=True)
        cases = kb.build_cases(tokenizer, passage, keys, length, args.pairs, args.seed)
        groups = [cases[i : i + args.batch_size] for i in range(0, len(cases), args.batch_size)]
        result = run_batches(
            directory,
            groups,
            device,
            rank,
            world,
            args.resume,
            lambda batch: predict(adapter, tokenizer, batch, device, args.precision == "bf16"),
            read_part,
        )
        if rank == 0:
            rows, ranks = result
            path = directory / "scores.jsonl"
            atomic_text(path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            summary = summarize(rows)
            if set(summary) != set(kb.TASKS) or any(
                s["pairs"] != args.pairs for s in summary.values()
            ):
                raise ValueError("Incomplete probe")
            results.append(
                {"length": length, "tasks": summary, "ranks": ranks, "sha256": sha256(path)}
            )
            atomic_json(args.output_dir / "results.json", {"config": config, "results": results})
            print(length, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser, adapters=[k for k in ADAPTERS if k.startswith("qwen3.8-")])
    parser.set_defaults(adapter="qwen3.8-kda-mhc")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--lengths", type=int, nargs="+", choices=kb.LENGTHS, default=list(kb.LENGTHS)
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.lengths)) != len(args.lengths):
        parser.error("Use a positive batch size and distinct lengths")
    run_distributed(args, evaluate)
