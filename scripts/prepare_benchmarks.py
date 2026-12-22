"""Prepare verified benchmark inputs and generate NVIDIA RULER v1 base prompts."""

import argparse
import gzip
import json
import os
import runpy
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_data import MODEL, REVISION, TOKENIZER_SHA256, load_tokenizer, sha256

SOURCES = json.loads(Path(__file__).with_name("benchmark_sources.json").read_text())
RULER_VERSION = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
EXPECTED = {
    "gsm8k-train.jsonl": 7473,
    "gsm8k-test.jsonl": 1319,
    "HumanEvalPlus.jsonl.gz": 164,
    "MbppPlus.jsonl.gz": 378,
}


def fetch(raw, name, offline):
    spec = SOURCES[name]
    path = raw / name
    if not path.exists() and not offline:
        temp = path.with_suffix(path.suffix + ".partial")
        with urlopen(spec["url"], timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if sha256(temp) != spec["sha256"]:
            raise ValueError(f"Download checksum mismatch: {name}")
        temp.replace(path)
    if not path.is_file() or sha256(path) != spec["sha256"]:
        raise ValueError(f"Missing or corrupt benchmark file: {name}")
    if name in EXPECTED:
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            field = "task_id" if name.endswith(".gz") else "question"
            rows = [json.loads(line)[field] for line in f]
        if len(rows) != EXPECTED[name] or (field == "task_id" and len(set(rows)) != len(rows)):
            raise ValueError(f"Invalid benchmark count: {name}")


# The pinned generator normally measures lengths with AutoTokenizer.tokenize().
# Use the training tokenizer directly, without loading a model or executing HF code.
TOKENIZER_BRIDGE = """
from tokenizers import Tokenizer

class Counter:
    def __init__(self, path):
        self.tokenizer = Tokenizer.from_file(path)
        self.tokenizer.encode_special_tokens = True

    def text_to_tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

def select_tokenizer(kind, path):
    return Counter(path)
"""


def adapt_qa(path):
    """Bound retries on short contexts. Remove whole distractors only, never evidence."""
    source = path.read_text()
    source = source.replace(
        "'query': d['question'],",
        "'query': d['question'], 'support': {t for t, _ in d['supporting_facts']},",
    )
    old = """            except:
                if used_docs > incremental:
                    used_docs -= incremental"""
    new = """            except AssertionError:
                row = QAS[index + args.pre_samples]
                docs = row['context']
                if used_docs > len(docs):
                    used_docs -= 1
                else:
                    # All optional added documents are gone. HotpotQA also supplies distractors.
                    removable = [d for d in docs if DOCS[d].split('\\n', 1)[0] not in row.get('support', set())]
                    if not row.get('support') or not removable:
                        raise
                    docs.remove(max(removable, key=lambda d: len(TOKENIZER.text_to_tokens(DOCS[d]))))
                    used_docs = len(docs)"""
    if source.count(old) != 1 or "'support':" not in source:
        raise ValueError("Unexpected upstream QA generator")
    path.write_text(source.replace(old, new))


def unpack(raw, temp):
    # Only use archives after fetch() has matched their pinned digests.
    with ZipFile(raw / "ruler.zip") as archive:
        archive.extractall(temp)
    scripts = temp / f"RULER-{RULER_VERSION}" / "scripts"
    source = scripts / "data" / "synthetic"
    data = source / "json"
    (scripts / "data" / "tokenizer.py").write_text(TOKENIZER_BRIDGE)
    adapt_qa(source / "qa.py")
    shutil.copyfile(Path(__file__).with_name("ruler_words.py"), source / "ruler_words.py")
    niah = source / "niah.py"
    original = niah.read_text()
    begin = original.index('words = [f"{adj}-{noun}"')
    end = original.index("# Positions", begin)
    niah.write_text(
        original[:begin]
        + "from ruler_words import Words\nwords = Words(adjs, nouns)\n"
        + original[end:]
    )
    for name in ("english_words.json", "squad.json", "hotpotqa.json"):
        shutil.copyfile(raw / name, data / name)
    # NVIDIA concatenates the sorted text files *before* blog HTML. The generator
    # takes only the beginning. Even its binary-search probes fit this prefix.
    urls = (data / "PaulGrahamEssays_URLs.txt").read_text().splitlines()
    wanted = sorted(Path(s).name for s in urls if s.endswith(".txt"))
    with ZipFile(raw / "essays.zip") as archive:
        essays = {Path(s).name: s for s in archive.namelist() if "/PaulGrahamEssays/" in s}
        text = "".join(archive.read(essays[k]).decode("utf-8") for k in wanted)
    if len(wanted) != 49 or len(text.split()) < 100_000:
        raise ValueError("Insufficient essay prefix")
    (data / "PaulGrahamEssays.json").write_text(json.dumps({"text": text}))
    with ZipFile(raw / "punkt_tab.zip") as archive:
        archive.extractall(temp / "tokenizers")
    return scripts


def check_rows(path, count, length, budget, tokenizer, task):
    lengths = []
    with path.open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            prompt = row["input"] + row["answer_prefix"]
            n = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
            if (
                row["index"] != i
                or not row["answer_prefix"].strip()
                or not row["outputs"]
                or not all(row["outputs"])
                or row["length"] != n + budget
                or not 0 < n <= length - budget
            ):
                raise ValueError(f"Invalid row {i} in {path.name} ({n} + {budget} / {length})")
            if task.startswith("niah_") and not all(a in row["input"] for a in row["outputs"]):
                raise ValueError(f"Missing evidence in {task}/{i}")
            lengths.append(n)
    if len(lengths) != count:
        raise ValueError(f"Wrong number of examples in {path}")
    return {
        "count": count,
        "min_input": min(lengths),
        "max_input": max(lengths),
        "input_tokens": sum(lengths),
        "max_new_tokens": budget,
        "sha256": sha256(path),
    }


def prepare(args):
    import yaml

    root = args.output_dir.resolve()
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda name: fetch(raw, name, args.offline), SOURCES))
    token_path = args.tokenizer_json or Path(
        hf_hub_download(MODEL, "tokenizer.json", revision=REVISION, local_files_only=args.offline)
    )
    tokenizer = load_tokenizer(token_path)
    target = root / "ruler"
    if target.exists():
        raise FileExistsError(f"Use a new directory to preserve existing data: {target}")
    with TemporaryDirectory(dir=root) as tmp:
        temp = Path(tmp)
        scripts = unpack(raw, temp)
        source = scripts / "data" / "synthetic"
        tasks = yaml.safe_load((scripts / "synthetic.yaml").read_text())
        base = runpy.run_path(str(source / "constants.py"))["TASKS"]
        output = temp / "prepared"
        output.mkdir()
        shutil.copyfile(token_path, output / "tokenizer.json")

        def generate(pair):
            length, name = pair
            task = tasks[name]
            config = base[task["task"]]
            folder = output / str(length)
            cmd = [
                sys.executable,
                str(source / (task["task"] + ".py")),
                "--save_dir",
                str(folder),
                "--save_name",
                name,
                "--subset",
                "test",
                "--tokenizer_path",
                str(output / "tokenizer.json"),
                "--tokenizer_type",
                "hf",
                "--max_seq_length",
                str(length),
                "--tokens_to_generate",
                str(config["tokens_to_generate"]),
                "--num_samples",
                str(args.samples),
                "--random_seed",
                str(args.seed),
                "--template",
                config["template"] + config["answer_prefix"],
            ]
            for key, value in task["args"].items():
                cmd.extend(["--" + key, str(value)])
            env = dict(
                os.environ,
                NLTK_DATA=str(temp),
                PYTHONHASHSEED="0",
                OPENBLAS_NUM_THREADS="1",
                TOKENIZERS_PARALLELISM="false",
            )
            run = subprocess.run(
                cmd, check=False, env=env, capture_output=True, text=True, timeout=600
            )
            if run.returncode:
                raise RuntimeError(f"{name}/{length}: {run.stderr[-1400:]}")
            path = folder / name / "test.jsonl"
            stats = check_rows(
                path, args.samples, length, config["tokens_to_generate"], tokenizer, name
            )
            print(length, name, stats, flush=True)
            return stats

        pairs = [(length, name) for length in args.lengths for name in tasks]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            files = {
                f"{length}/{name}": stats
                for (length, name), stats in zip(pairs, pool.map(generate, pairs), strict=True)
            }
        manifest = {
            "version": 1,
            "upstream": RULER_VERSION,
            "protocol": "base",
            "seed": args.seed,
            "lengths": args.lengths,
            "tasks": list(tasks),
            "samples": args.samples,
            "tokenizer_sha256": TOKENIZER_SHA256,
            "sources": SOURCES,
            "other_benchmarks": EXPECTED,
            "files": files,
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(target)
        print("Verified RULER samples:", len(files) * args.samples, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[2048, 4096, 8192, 16384])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if (
        not 1 <= args.samples <= 7405
        or args.workers < 1
        or not 0 <= args.seed < 2**32
        or len(args.lengths) != len(set(args.lengths))
        or not all(2048 <= n <= 16384 for n in args.lengths)
    ):
        parser.error(
            "Use distinct lengths in 2048..16384, 1..7405 samples, positive workers and a uint32 seed"
        )
    prepare(args)


if __name__ == "__main__":
    main()
