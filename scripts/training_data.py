"""Sequential, non-repeating batches over the corpus written by prepare_data.py."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from scripts import prepare_data


@dataclass(frozen=True)
class Corpus:
    train: np.ndarray
    val: np.ndarray
    manifest_sha256: str

    @classmethod
    def open(cls, directory: Path) -> "Corpus":
        raw = (directory / "manifest.json").read_bytes()
        meta = json.loads(raw)
        recipe = meta["recipe"]
        if (
            recipe["format_version"] != prepare_data.FORMAT_VERSION
            or recipe["tokenizer"]["sha256"] != prepare_data.TOKENIZER_SHA256
            or meta["vocab_size"] != prepare_data.VOCAB_SIZE
            or meta["eos_token_id"] != prepare_data.EOS
            or meta["dtype"] != "<u2"
        ):
            raise ValueError("Expected the pinned SmolLM2 tokenizer and uint16 corpus format")

        def read(split: str) -> np.ndarray:
            path = directory / f"{split}.bin"
            count = meta[split]["tokens"]
            if path.stat().st_size != 2 * count:
                raise ValueError(f"{path} size disagrees with manifest.json")
            if not count:
                return np.empty(0, dtype="<u2")
            return np.memmap(path, mode="r", dtype="<u2")

        return cls(read("train"), read("val"), hashlib.sha256(raw).hexdigest())


@dataclass(frozen=True)
class BatchLayout:
    batch_size: int
    seq_len: int
    world_size: int
    grad_accum: int

    @property
    def tokens_per_microstep(self) -> int:
        return self.batch_size * self.seq_len * self.world_size

    @property
    def tokens_per_step(self) -> int:
        return self.tokens_per_microstep * self.grad_accum

    def batch(
        self, tokens: np.ndarray, microstep: int, rank: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Adjacent sequences share one boundary token (target, then input).
        # No target is repeated or dropped inside the consumed prefix.
        length = self.batch_size * self.seq_len
        start = (microstep * self.world_size + rank) * length
        stop = start + length + 1
        if stop > len(tokens):
            raise ValueError("Batch exceeds available tokens")
        chunk = torch.from_numpy(tokens[start:stop].astype(np.int64)).to(device)
        return chunk[:-1].view(self.batch_size, -1), chunk[1:].view(self.batch_size, -1)
