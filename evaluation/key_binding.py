"""Controlled RULER-derived key swaps. Only the prompt token IDs enter generation."""

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from scripts.prepare_data import sha256

TASKS = ("niah_multivalue", "niah_multiquery")
LENGTHS = (2048, 4096, 8192, 16384)
COUNTS = (2, 3, 4, 5, 6)
BUDGET = 128
VALUES = 16
NUMBER = re.compile(r"(?<![0-9])[0-9]{7}(?![0-9])")
FACT = re.compile(r"One of the special magic numbers for ([^\n]+?) is: ([0-9]{7})\.")
QUESTION = "\nWhat are all the special magic numbers for "


@dataclass(frozen=True)
class Case:
    task: str
    pair: int
    side: int
    tokens: list[int]
    numbers: list[str]
    wanted: list[int]
    alternate: list[int]
    distances: list[int]

    @property
    def budget(self):
        return BUDGET

    @property
    def inputs(self):
        return len(self.tokens)

    def metadata(self):
        return {
            "task": self.task,
            "pair": self.pair,
            "side": self.side,
            "count": len(self.wanted),
            "wanted": self.wanted,
            "alternate": self.alternate,
            "distances": self.distances,
            "prompt_sha256": hashlib.sha256(bytes_from_ids(self.tokens)).hexdigest(),
        }


def bytes_from_ids(ids):
    import sys
    from array import array

    values = array("I", ids)
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def source(directory: Path, manifest, tokenizer):
    """Strip the original four facts and question. Retain the instruction and prose."""
    keys = set()
    for n in LENGTHS:
        path = directory / str(n) / TASKS[1] / "test.jsonl"
        if sha256(path) != manifest["files"][f"{n}/{TASKS[1]}"]["sha256"]:
            raise ValueError("Wrong source file")
        rows = list(map(json.loads, path.read_text().splitlines()))
        for row in rows:
            keys.update(k for k, _ in FACT.findall(row["input"]))
    passage = max(rows, key=lambda x: x["length"])["input"].rsplit(QUESTION, 1)[0]
    passage, count = FACT.subn("", passage)
    if count != 4 or NUMBER.search(passage) or QUESTION in passage:
        raise ValueError("Unexpected background")
    keys = sorted(
        k
        for k in keys
        if re.fullmatch("[a-z]+-[a-z]+", k)
        and k not in passage
        and len(tokenizer.encode(" " + k, add_special_tokens=False).ids) == 4
    )
    if len(keys) < VALUES:
        raise ValueError("Not enough distinct keys")
    return passage, keys


def query(keys):
    label = (
        keys[0]
        if len(keys) == 1
        else (" and ".join(keys) if len(keys) == 2 else ", ".join(keys[:-1]) + ", and " + keys[-1])
    )
    return (
        QUESTION
        + label
        + " mentioned in the provided text?"
        + " The special magic numbers for "
        + label
        + " mentioned in the provided text are"
    )


def assignments(task, n, keys, rng):
    if task == TASKS[0]:
        # Four keys. A and B occur equally often, and all 16 facts look identical.
        facts = [keys[0]] * n + [keys[1]] * n + [keys[2]] * (8 - n) + [keys[3]] * (8 - n)
        queries = [[keys[0]], [keys[1]]]
    elif task == TASKS[1]:
        facts = list(keys)
        queries = [keys[:n], keys[n : 2 * n]]
    else:
        raise ValueError(task)
    rng.shuffle(facts)
    targets = [[i for k in q for i, key in enumerate(facts) if key == k] for q in queries]
    return facts, queries, targets


def build_cases(tokenizer, passage, keys, length, pairs, seed):
    """Stratify insertions over the document and hold the design fixed across lengths."""
    if length not in LENGTHS or pairs <= 0 or pairs % len(COUNTS):
        raise ValueError("Use a supported length and a positive multiple of five pairs")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    bg = tokenizer.encode(passage, add_special_tokens=False)
    # Insert at word boundaries, preserving the tokenization of the surrounding text.
    cuts = [i for i, s in enumerate(bg.tokens) if s.startswith("Ġ") and len(s) > 1 and i > 55]
    cases = []
    for task in TASKS:
        counts = list(COUNTS) * (pairs // len(COUNTS))
        random.Random(f"{seed}/{task}").shuffle(counts)
        for pair, n in enumerate(counts):
            rng = random.Random(f"{seed}/{task}/{pair}")
            chosen = rng.sample(keys, VALUES)
            facts, queries, targets = assignments(task, n, chosen, rng)
            numbers = [str(i) for i in rng.sample(range(1_000_000, 10_000_000), VALUES)]
            lines = [
                encode(f" One of the special magic numbers for {k} is: {v}.")
                for k, v in zip(facts, numbers, strict=True)
            ]
            tails = [encode(query(q)) for q in queries]
            if len(tails[0]) != len(tails[1]) or len(set(map(len, lines))) != 1:
                raise ValueError("Unmatched token lengths")
            size = length - BUDGET - sum(map(len, lines)) - len(tails[0])
            if not 1200 <= size <= len(bg.ids):
                raise ValueError("Insufficient background")
            # Keep a safety margin after the final fact, including at the 2K length.
            valid = [i for i in cuts if i < size - 160]
            body = []
            ends = []
            last = 0
            for j, line in enumerate(lines):
                start = j * len(valid) // VALUES
                stop = (j + 1) * len(valid) // VALUES
                cut = valid[start + int(rng.random() * (stop - start))]
                body.extend(bg.ids[last:cut])
                body.extend(line)
                ends.append(len(body) - 2)  # last digit, before period
                last = cut
            body.extend(bg.ids[last:size])
            for side in (0, 1):
                tokens = body + tails[side]
                distances = [len(tokens) - 1 - i for i in ends]
                if len(tokens) != length - BUDGET or min(distances) < 128:
                    raise ValueError("Wrong context budget or local evidence")
                cases.append(
                    Case(
                        task,
                        pair,
                        side,
                        tokens,
                        numbers,
                        targets[side],
                        targets[1 - side],
                        distances,
                    )
                )
    return cases


def check_case(case, tokenizer):
    """Independently check the text seen by the model, including evidence alignment."""
    text = tokenizer.decode(case.tokens, skip_special_tokens=False)
    if (
        NUMBER.findall(text) != case.numbers
        or tokenizer.encode(text, add_special_tokens=False).ids != case.tokens
    ):
        raise ValueError("Noncanonical prompt or stray numbers")
    body, tail = text.rsplit(QUESTION, 1)
    facts = FACT.findall(body)
    label = tail.split(" mentioned in the provided text?")[0]
    keys = re.findall(r"[a-z]+-[a-z]+", label)
    ids = [i for key in keys for i, (k, v) in enumerate(facts) if k == key]
    if ids != case.wanted or set(ids) & set(case.alternate) or len(ids) != len(case.alternate):
        raise ValueError("Key binding mismatch")
    for v, d in zip(case.numbers, case.distances, strict=True):
        end = case.inputs - d
        if tokenizer.decode(case.tokens[end - 7 : end]) != v:
            raise ValueError("Wrong digit positions")


def extract(text):
    return NUMBER.findall(text)


def classify(case, numbers):
    # Body position for copied values, -1 for any non-context number.
    return [case.numbers.index(x) if x in case.numbers else -1 for x in numbers]
