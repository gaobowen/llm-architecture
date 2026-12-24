"""Build full PG-19 test books and four zero-shot choice tasks from pinned sources."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.choices import TASKS, prepare_question
from scripts.prepare_data import MODEL, REVISION, TOKENIZER_SHA256, load_tokenizer, sha256

SOURCES = json.loads(Path(__file__).with_name("likelihood_sources.json").read_text())
PG_WORDS = 6_966_499


def fetch(raw, name, offline):
    spec = SOURCES[name]
    path = raw / (name + (".txt" if name == "pg19_ids" else ".parquet"))
    if not path.exists() and not offline:
        temp = path.with_suffix(".partial")
        with urlopen(spec["url"], timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if sha256(temp) != spec["sha256"]:
            raise ValueError(f"Download checksum mismatch: {name}")
        temp.replace(path)
    if not path.is_file() or sha256(path) != spec["sha256"]:
        raise ValueError(f"Missing or corrupt dataset: {name}")
    return path


def prepare_books(paths, output, tokenizer):
    ids = [Path(s).stem for s in paths["pg19_ids"].read_text().splitlines()]
    rows = pq.read_table(paths["pg19"], columns=["url", "text"]).to_pylist()
    if [r["url"].split("/")[-1] for r in rows] != ids or len(ids) != SOURCES["pg19"]["count"]:
        raise ValueError("PG-19 test books differ from the published split")
    books = []
    with (output / "pg19.bin").open("wb") as out:
        for key, row in zip(ids, rows, strict=True):
            text = row["text"]
            tokens = tokenizer.encode(text, add_special_tokens=False).ids
            if not tokens:
                raise ValueError("Empty PG-19 book")
            books.append({"id": key, "tokens": len(tokens), "words": len(text.split())})
            np.asarray(tokens, dtype="<u2").tofile(out)
    if sum(b["words"] for b in books) != PG_WORDS:
        raise ValueError("PG-19 word count disagrees with published test total")
    return books


def prepare(root, token_path, offline):
    raw = root / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    dest = root / "prepared"
    if dest.exists():
        raise FileExistsError(f"Use a new directory: {dest}")
    paths = {name: fetch(raw, name, offline) for name in SOURCES}
    token_path = token_path or Path(
        hf_hub_download(MODEL, "tokenizer.json", revision=REVISION, local_files_only=offline)
    )
    tokenizer = load_tokenizer(token_path)
    with TemporaryDirectory(dir=root) as tmp:
        output = Path(tmp) / "prepared"
        output.mkdir()
        books = prepare_books(paths, output, tokenizer)
        print("pg19", len(books), "books", sum(b["tokens"] for b in books), "tokens", flush=True)
        for task in TASKS:
            rows = pq.read_table(paths[task]).to_pylist()
            if len(rows) != SOURCES[task]["count"]:
                raise ValueError(f"Wrong row count: {task}")
            with (output / f"{task}.jsonl").open("w") as out:
                for i, row in enumerate(rows):
                    item = prepare_question(tokenizer, task, i, row)
                    out.write(json.dumps(item, separators=(",", ":")) + "\n")
            print(task, len(rows), "questions", flush=True)
        manifest = {
            "version": 1,
            "tokenizer_sha256": TOKENIZER_SHA256,
            "sources": SOURCES,
            "books": books,
            "sha256": {f.name: sha256(f) for f in sorted(output.iterdir())},
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(dest)
    print("Manifest SHA-256", sha256(dest / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.output_dir, args.tokenizer_json, args.offline)
