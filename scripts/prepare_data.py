"""Build a reproducible SmolLM2 corpus from local pretraining shards."""

import argparse
import gzip
import hashlib
import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import batched, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from tqdm import tqdm

MODEL = "HuggingFaceTB/SmolLM2-1.7B"
REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
VOCAB_SIZE = 49_152
EOS = 0
SOURCES = ("fineweb", "finemath", "codeparrot")
PARTS = (15, 2, 3)
# The cached index records the exclusive end in tokens and a split flag per document.
RECORD = struct.Struct("<Q?")
INDEX = np.dtype([("end", "<u8"), ("val", "?")])
FORMAT_VERSION = 1


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_tokenizer(path: Path | None) -> Tokenizer:
    if path is None:
        path = Path(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
    if sha256(path) != TOKENIZER_SHA256:
        raise ValueError(f"{path}: tokenizer.json does not match {MODEL}@{REVISION}")
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size() != VOCAB_SIZE or tokenizer.token_to_id("<|endoftext|>") != EOS:
        raise ValueError("Unexpected SmolLM2 vocabulary or EOS")
    # Treat literal control strings in web pages and source code as ordinary text.
    tokenizer.encode_special_tokens = True
    return tokenizer


def discover(args: argparse.Namespace) -> dict[str, list[Path]]:
    root = args.data_dir
    dirs = {
        "fineweb": args.fineweb_dir or root / "fineweb-edu/sample/10BT",
        "finemath": args.finemath_dir or root / "finemath/finemath-4plus",
        "codeparrot": args.codeparrot_dir or root / "codeparrot-clean",
    }
    files = {}
    for name, directory in dirs.items():
        patterns = ("*.json.gz", "*.jsonl.gz") if name == "codeparrot" else ("*.parquet",)
        paths = sorted(p for glob in patterns for p in directory.glob(glob) if p.is_file())
        if not paths:
            raise ValueError(f"No {name} shards in {directory} (use --{name}-dir)")
        files[name] = paths
    return files


def read_rows(path: Path, batch_size: int) -> Iterator[str | None]:
    if path.suffix == ".parquet":
        with pq.ParquetFile(path) as parquet:
            if "text" not in parquet.schema_arrow.names:
                raise ValueError(f"{path}: missing text column")
            for batch in parquet.iter_batches(batch_size=batch_size, columns=["text"]):
                yield from batch.column(0).to_pylist()
    else:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)["content"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSONL or missing content") from exc


def is_validation(text: str, seed: int, fraction: float) -> bool:
    # A duplicate, even in a different corpus or shard, always gets the same split.
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8, person=seed.to_bytes(8)).digest()
    return int.from_bytes(digest) < fraction * 2**64


def write_manifest(directory: Path, meta: dict) -> None:
    meta["sha256"] = {p.name: sha256(p) for p in sorted(directory.iterdir()) if p.is_file()}
    (directory / "manifest.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def verified_manifest(directory: Path) -> dict:
    meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in meta["sha256"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Checksum mismatch: {directory / name}")
    return meta


@dataclass
class Shard:
    directory: Path
    stats: dict


def tokenize_shard(
    path: Path, target: Path, tokenizer: Tokenizer, args: argparse.Namespace, limit: int | None
) -> Shard:
    if target.exists():
        print(f"Reusing {path.name}", flush=True)
        return Shard(target, verified_manifest(target))

    target.parent.mkdir(parents=True, exist_ok=True)
    stats = {"rows": 0, "skipped": 0, "train": 0, "val": 0}
    rows = islice(read_rows(path, args.batch_size), limit)
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp)
        with (
            (stage / "tokens.bin").open("wb") as tokens,
            (stage / "docs.idx").open("wb") as docs,
            tqdm(desc=path.name, unit="doc", unit_scale=True) as progress,
        ):
            for batch in batched(rows, args.batch_size):
                texts = []
                for text in batch:
                    stats["rows"] += 1
                    if text is not None and not isinstance(text, str):
                        raise ValueError(f"{path}: row {stats['rows']} is not text")
                    if text is None or not text.strip():
                        stats["skipped"] += 1
                        continue
                    texts.append(text)
                encodings = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
                for text, encoding in zip(texts, encodings, strict=True):
                    ids = encoding.ids
                    ids.append(EOS)
                    val = is_validation(text, args.seed, args.val_fraction)
                    stats["val" if val else "train"] += len(ids)
                    tokens.write(np.asarray(ids, dtype="<u2").tobytes())
                    docs.write(RECORD.pack(stats["train"] + stats["val"], val))
                progress.update(len(batch))
        write_manifest(stage, stats)
        stage.rename(target)
    return Shard(target, stats)


def documents(shards: list[Shard], val: bool, seed: int) -> Iterator[np.ndarray]:
    """Shuffle training shards and local blocks of documents without random disk-wide reads."""
    rng = np.random.default_rng(seed)
    order = list(shards)
    if not val:
        rng.shuffle(order)
    for shard in order:
        if not shard.stats["val" if val else "train"]:
            continue
        index = np.memmap(shard.directory / "docs.idx", mode="r", dtype=INDEX)
        tokens = np.memmap(shard.directory / "tokens.bin", mode="r", dtype="<u2")
        for offset in range(0, len(index), 4096):
            rows = np.flatnonzero(index["val"][offset : offset + 4096] == val) + offset
            if not val:
                rng.shuffle(rows)
            for i in rows:
                start = index["end"][i - 1] if i else 0
                yield tokens[start : index["end"][i]]


def quotas(available: list[int], requested: int | None) -> list[int]:
    groups = min(n // weight for n, weight in zip(available, PARTS))
    maximum = groups * sum(PARTS)
    if not maximum or (requested is not None and requested > maximum):
        raise ValueError(
            f"Not enough training data for 75/10/15. Available tokens: "
            f"{dict(zip(SOURCES, available))}. Maximum without repetition: {maximum:,}."
        )
    return [weight * ((requested or maximum) // sum(PARTS)) for weight in PARTS]


def write_split(
    directory: Path, split: str, shards: dict[str, list[Shard]], seed: int, budget: int | None
) -> dict:
    val = split == "val"
    available = [sum(s.stats[split] for s in shards[name]) for name in SOURCES]
    targets = available if val else quotas(available, budget)
    streams = [documents(shards[name], val, seed + i) for i, name in enumerate(SOURCES)]
    counts = [0] * len(SOURCES)
    docs = [0] * len(SOURCES)
    clipped = []
    total = 0
    with (
        (directory / f"{split}.bin").open("wb") as tokens,
        (directory / f"{split}.idx").open("wb") as offsets,
        (directory / f"{split}.src").open("wb") as sources,
        tqdm(total=sum(targets), desc=split, unit="tok", unit_scale=True) as progress,
    ):
        offsets.write(struct.pack("<Q", 0))
        active = {i for i, target in enumerate(targets) if target}
        while active:
            # Keep each prefix close to the target mix, even with unequal document lengths.
            i = min(active, key=lambda k: (counts[k] / targets[k], k))
            doc = next(streams[i])
            left = targets[i] - counts[i]
            if len(doc) > left:
                # Only the last document in each training source can be shortened.
                doc = doc[:left].copy()
                doc[-1] = EOS
                clipped.append(SOURCES[i])
            tokens.write(doc.tobytes())
            sources.write(bytes([i]))
            total += len(doc)
            offsets.write(struct.pack("<Q", total))
            counts[i] += len(doc)
            docs[i] += 1
            progress.update(len(doc))
            if counts[i] == targets[i]:
                active.remove(i)
    return {
        "tokens": total,
        "tokens_by_source": dict(zip(SOURCES, counts)),
        "available_by_source": dict(zip(SOURCES, available)),
        "documents_by_source": dict(zip(SOURCES, docs)),
        "clipped_last_document": clipped,
    }


def prepare(args: argparse.Namespace) -> dict:
    files = discover(args)
    label = f"preview-{args.max_docs_per_source}" if args.max_docs_per_source else "smollm2"
    output = args.output_dir or args.data_dir / "processed" / label
    cache = output.parent / ".token-cache"
    config = {
        "format_version": FORMAT_VERSION,
        "tokenizer": {"repo": MODEL, "revision": REVISION, "sha256": TOKENIZER_SHA256},
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "max_docs_per_source": args.max_docs_per_source,
    }
    inputs = {}
    for name, paths in files.items():
        inputs[name] = []
        for path in paths:
            # A preview must not read tens of GB just to hash files it won't process.
            if args.max_docs_per_source:
                stat = path.stat()
                identity = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            else:
                print(f"Hashing {path.name}", flush=True)
                identity = {"sha256": sha256(path)}
            inputs[name].append({"name": path.name, **identity})
    recipe = {
        **config,
        "inputs": inputs,
        "train_tokens": args.train_tokens,
        "train_weights": {name: p / sum(PARTS) for name, p in zip(SOURCES, PARTS)},
    }
    if output.exists() and any(output.iterdir()):
        manifest = output / "manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_text()).get("recipe") != recipe:
            raise ValueError(f"{output} already contains other data. Use a new --output-dir.")
        print(f"Verifying existing dataset: {output}", flush=True)
        return verified_manifest(output)

    tokenizer = load_tokenizer(args.tokenizer_json)
    shards = {name: [] for name in SOURCES}
    for name, paths in files.items():
        remaining = args.max_docs_per_source
        for path, info in zip(paths, inputs[name], strict=True):
            if remaining == 0:
                break
            key = json.dumps([config, name, info, remaining], sort_keys=True).encode()
            target = cache / name / hashlib.sha256(key).hexdigest()
            shard = tokenize_shard(path, target, tokenizer, args, remaining)
            shards[name].append(shard)
            if remaining is not None:
                remaining -= shard.stats["rows"]

    meta = {
        "recipe": recipe,
        "source_ids": {str(i): name for i, name in enumerate(SOURCES)},
        "vocab_size": VOCAB_SIZE,
        "eos_token_id": EOS,
        "dtype": "<u2",
        "skipped_rows": {k: sum(s.stats["skipped"] for s in v) for k, v in shards.items()},
    }
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        for split in ("train", "val"):
            meta[split] = write_split(stage, split, shards, args.seed, args.train_tokens)
        write_manifest(stage, meta)
        stage.rename(output)
    print(f"Created {output}", flush=True)
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Root of the three local corpora"
    )
    parser.add_argument("--output-dir", type=Path, help="Default: DATA_DIR/processed/smollm2")
    for name in SOURCES:
        parser.add_argument(f"--{name}-dir", type=Path, help=f"Override the {name} shard directory")
    parser.add_argument("--tokenizer-json", type=Path, help="Use the pinned tokenizer.json offline")
    parser.add_argument("--seed", type=int, default=42, help="Split and shuffle seed (default: 42)")
    parser.add_argument(
        "--val-fraction", type=float, default=0.01, help="Document fraction (default: 0.01)"
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Documents per tokenizer batch")
    parser.add_argument(
        "--max-docs-per-source", type=int, help="Preview the first N rows per source"
    )
    parser.add_argument(
        "--train-tokens",
        type=int,
        help="Multiple of 20 including EOS; default: maximum without repetition",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must fit in an unsigned 64-bit integer")
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")
    if args.batch_size <= 0 or (
        args.max_docs_per_source is not None and args.max_docs_per_source <= 0
    ):
        parser.error("Batch size and preview size must be positive")
    if args.train_tokens is not None and (args.train_tokens <= 0 or args.train_tokens % sum(PARTS)):
        parser.error("--train-tokens must be a positive multiple of 20")
    return args


def main() -> None:
    args = parse_args()
    try:
        meta = prepare(args)
    except (ValueError, OSError, EOFError) as exc:
        raise SystemExit(f"Data preparation failed: {exc}") from exc
    for split in ("train", "val"):
        stats = meta[split]
        print(f"{split}: {stats['tokens']:,} tokens, {stats['tokens_by_source']}")
    print("Available training tokens:", meta["train"]["available_by_source"])
    if args.val_fraction and not meta["val"]["tokens"]:
        print("Warning: no validation documents. Increase sample size or --val-fraction.")


if __name__ == "__main__":
    main()
