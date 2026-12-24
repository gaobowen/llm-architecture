"""Teacher-forced scoring for candidate completions and rolling book windows."""

import json
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from evaluation import choices


@dataclass(frozen=True)
class Window:
    key: tuple[int, int]  # (question, option) or (book, first target offset)
    ids: np.ndarray  # history followed by targets
    start: int  # first target index in ids
    budget: int  # group windows with the same prefill length
    prefix: int = 0

    @property
    def inputs(self):
        return len(self.ids) - 1

    @property
    def count(self):
        return len(self.ids) - self.start


def choice_windows(questions):
    for question in questions:
        for option, data in enumerate(question["choices"]):
            yield Window((question["index"], option), np.asarray(data["ids"]), data["start"], 0)


def book_windows(tokens, books, length, stride, eos):
    """Use one EOS as initial context. No final EOS, padding or overlap is scored."""
    if not 0 < stride <= length:
        raise ValueError("Require 0 < stride <= context length")
    offset = 0
    for index, book in enumerate(books):
        size = book["tokens"]
        seq = np.empty(size + 1, dtype=tokens.dtype)
        seq[0] = eos
        seq[1:] = tokens[offset : offset + size]
        offset += size
        for start in range(0, size, stride):
            prefix = min(start, length - stride)
            ids = seq[start - prefix : start + stride + 1]
            yield Window((index, start), ids, prefix + 1, prefix + stride, prefix)
    if offset != len(tokens):
        raise ValueError("PG-19 file size differs from book lengths")


@torch.inference_mode()
def predict(adapter, batch, device, bf16):
    prefix = batch[0].prefix
    ids = np.zeros((len(batch), max(w.inputs for w in batch) + 1), dtype=np.int64)
    mask = np.zeros((len(batch), ids.shape[1] - 1 - prefix), dtype=bool)
    for i, w in enumerate(batch):
        if w.prefix != prefix or not prefix < w.start <= w.inputs:
            raise ValueError("Invalid prefill or target range")
        ids[i, : w.inputs + 1] = w.ids
        mask[i, w.start - 1 - prefix : w.inputs - prefix] = True
    # Compute indices on CPU to avoid nonzero() synchronization on CUDA.
    positions = tuple(torch.from_numpy(x).to(device) for x in np.nonzero(mask))
    tokens = torch.from_numpy(ids).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = adapter.scoring_logits(tokens[:, :-1], prefix, positions)
    targets = tokens[:, prefix + 1 :][positions]
    losses = F.cross_entropy(logits.float(), targets, reduction="none")
    offsets = np.cumsum([0] + [w.count for w in batch[:-1]])
    nlls = np.add.reduceat(losses.cpu().numpy(), offsets, dtype=np.float64)
    return [
        {"key": list(w.key), "tokens": w.count, "nll": float(nll)}
        for w, nll in zip(batch, nlls, strict=True)
    ]


def read_part(path, batch):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row, w in zip(rows, batch, strict=True):
        if (
            row["key"] != list(w.key)
            or row["tokens"] != w.count
            or not math.isfinite(row["nll"])
            or row["nll"] < 0
        ):
            raise ValueError(f"Invalid likelihood in {path}")
    return rows


def score_choices(questions, rows):
    lookup = {tuple(r["key"]): -r["nll"] for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicated choice scores")
    predictions = []
    for q in questions:
        ll = [lookup.pop((q["index"], i)) for i in range(len(q["choices"]))]
        predictions.append(choices.classify(q, ll))
    if lookup:
        raise ValueError("Extra choice scores")
    return predictions


def score_books(books, rows):
    ordered = sorted(rows, key=lambda r: r["key"])
    offsets = [0] * len(books)
    for row in ordered:
        index, start = row["key"]
        if start != offsets[index] or row["tokens"] <= 0:
            raise ValueError("Duplicated or missing PG-19 targets")
        offsets[index] += row["tokens"]
    if offsets != [b["tokens"] for b in books]:
        raise ValueError("Incomplete PG-19 book coverage")
    tokens = sum(offsets)
    words = sum(b["words"] for b in books)
    nll = math.fsum(r["nll"] for r in ordered)
    return {
        "books": len(books),
        "windows": len(ordered),
        "tokens": tokens,
        "words": words,
        "nll": nll,
        "loss": nll / tokens,
        "token_ppl": math.exp(nll / tokens),
        "word_ppl": math.exp(nll / words),
    }
