"""Paired distractor and key-swap evaluation on the two final 305M checkpoints."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import key_binding as kb
from evaluation.adapters import ADAPTERS
from evaluation.batching import atomic_json, atomic_text, run_batches
from evaluation.binding_decode import ranked_numbers, search_cost
from evaluation.generation import generate
from evaluation.ruler import load_manifest
from evaluation.runtime import add_runtime_args, prepare_output, run_distributed
from evaluation.separator import Separator
from scripts.prepare_data import EOS, load_tokenizer, sha256
from scripts.train import git_info


def predict(adapter, tokenizer, batch, device, bf16):
    for case in batch:
        kb.check_case(case, tokenizer)
    prompts = [case.tokens for case in batch]
    results = [case.metadata() for case in batch]
    for mode in ("free", "separator"):
        decoder = adapter if mode == "free" else Separator(adapter, batch, tokenizer, device)
        outputs = generate(decoder, prompts, kb.BUDGET, device, eos=EOS, bf16=bf16)
        for result, case, output in zip(results, batch, outputs, strict=True):
            text = tokenizer.decode(output.tokens, skip_special_tokens=False)
            numbers = kb.extract(text)
            result[mode] = {
                "tokens": len(output.tokens),
                "finish": output.finish_reason,
                "prediction": text,
                "values": kb.classify(case, numbers),
                "distinct": len(set(numbers)),
            }
    ranked = ranked_numbers(adapter, tokenizer, prompts, device, bf16)
    for result, case, values in zip(results, batch, ranked, strict=True):
        result["ranked"] = {
            "prediction": values,
            "values": kb.classify(case, values),
            "distinct": len(set(values)),
        }
    return results


def read_part(path, batch):
    rows = list(map(json.loads, path.read_text().splitlines()))
    for r, case in zip(rows, batch, strict=True):
        if any(r[k] != v for k, v in case.metadata().items()):
            raise ValueError("Misaligned prompt")
        for mode in ("free", "separator", "ranked"):
            arm = r[mode]
            if mode == "ranked":
                numbers = arm["prediction"]
                if (
                    len(numbers) != 6
                    or len(set(numbers)) != 6
                    or not all(kb.NUMBER.fullmatch(x) for x in numbers)
                ):
                    raise ValueError("Invalid ranking")
            else:
                numbers = kb.extract(arm["prediction"])
                if not (
                    arm["finish"] == "eos"
                    and 0 <= arm["tokens"] < kb.BUDGET
                    or arm["finish"] == "length"
                    and arm["tokens"] == kb.BUDGET
                ):
                    raise ValueError("Invalid generation length")
            if arm["values"] != kb.classify(case, numbers) or arm["distinct"] != len(set(numbers)):
                raise ValueError("Inconsistent predictions")
    return rows


def evaluate(args, device, rank, world):
    prepare_output(args.output_dir, rank)
    arch = {"hysparse2": "HySparse2", "hysparse2-loom": "HySparse2-Loom"}[args.adapter]
    meta = Path(__file__).resolve().parents[1] / "docs" / arch / "evaluation/ruler.json"
    original = json.loads(meta.read_text())["config"]
    if sha256(args.data_dir / "manifest.json") != original["manifest_sha256"]:
        raise ValueError("RULER source mismatch")
    if rank == 0 and sha256(args.checkpoint) != original["checkpoint_sha256"]:
        raise ValueError("Expected final checkpoint")
    if world > 1:
        dist.barrier()
    adapter = ADAPTERS[args.adapter](args.checkpoint, device)
    if adapter.step != original["checkpoint_step"] or adapter.seq_len != 2048:
        raise ValueError("Wrong checkpoint step or training length")
    tokenizer = load_tokenizer(args.data_dir / "tokenizer.json")
    passage, keys = kb.source(args.data_dir, load_manifest(args.data_dir), tokenizer)
    config = {
        key: original[key]
        for key in ("manifest_sha256", "checkpoint_step", "checkpoint_sha256", "training_length")
    }
    config.update(
        adapter=args.adapter,
        git=git_info(),
        world=world,
        precision=args.precision,
        device=device.type,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        seed=args.seed,
        pairs=args.pairs,
        inputs_reserved=kb.BUDGET,
        batch_size=args.batch_size,
        lengths=args.lengths,
        counts=kb.COUNTS,
        tasks=kb.TASKS,
        values=kb.VALUES,
        budget=kb.BUDGET,
        beam_width=3,
        slots=6,
        beam_predictions=search_cost(),
    )
    if rank == 0:
        print(json.dumps(config), flush=True)
    results = []
    for n in args.lengths:
        directory = args.output_dir / str(n)
        directory.mkdir(exist_ok=True)
        cases = kb.build_cases(tokenizer, passage, keys, n, args.pairs, args.seed)
        groups = [cases[i : i + args.batch_size] for i in range(0, len(cases), args.batch_size)]
        stats = run_batches(
            directory,
            groups,
            device,
            rank,
            world,
            False,
            lambda batch: predict(adapter, tokenizer, batch, device, args.precision == "bf16"),
            read_part,
        )
        if rank == 0:
            rows, ranks = stats
            path = directory / "records.jsonl"
            atomic_text(
                path,
                "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows),
            )
            elapsed = max(r["seconds"] for r in ranks)
            results.append(
                {
                    "length": n,
                    "count": len(rows),
                    "sha256": sha256(path),
                    "ranks": ranks,
                    "seconds": elapsed,
                }
            )
            atomic_json(args.output_dir / "results.json", {"config": config, "results": results})
            print(f"{n}: {len(rows)} prompts in {elapsed:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=100, help="Document pairs per length and task")
    parser.add_argument(
        "--lengths", type=int, nargs="+", choices=kb.LENGTHS, default=list(kb.LENGTHS)
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if (
        args.adapter not in ("hysparse2", "hysparse2-loom")
        or args.pairs <= 0
        or args.pairs % 5
        or args.batch_size <= 0
        or args.batch_size % 2
        or len(set(args.lengths)) != len(args.lengths)
    ):
        parser.error("Need original model, multiple of five pairs, even batch and distinct lengths")
    run_distributed(args, evaluate)


if __name__ == "__main__":
    main()
