"""Token-weighted next-token perplexity on the original packed validation stream."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.prepare_data import EOS, SOURCES, TOKENIZER_SHA256, sha256


@dataclass(frozen=True)
class ValidationSet:
    tokens: np.ndarray
    ends: np.ndarray
    sources: np.ndarray
    target_counts: np.ndarray

    @classmethod
    def open(cls, directory: Path, manifest_sha256: str):
        manifest = directory / "manifest.json"
        if sha256(manifest) != manifest_sha256:
            raise ValueError("Dataset manifest does not match the training checkpoint")
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            meta["dtype"] != "<u2"
            or meta["eos_token_id"] != EOS
            or meta["recipe"]["tokenizer"]["sha256"] != TOKENIZER_SHA256
            or meta["source_ids"] != {str(i): s for i, s in enumerate(SOURCES)}
        ):
            raise ValueError("Incompatible token format, tokenizer or source mapping")
        for name in ("val.bin", "val.idx", "val.src"):
            if sha256(directory / name) != meta["sha256"][name]:
                raise ValueError(f"Checksum mismatch: {name}")
        val = meta["val"]
        if val["tokens"] < 2 or (directory / "val.bin").stat().st_size != 2 * val["tokens"]:
            raise ValueError("Invalid or empty validation stream")
        tokens = np.memmap(directory / "val.bin", mode="r", dtype="<u2")
        offsets = np.fromfile(directory / "val.idx", dtype="<u8")
        sources = np.fromfile(directory / "val.src", dtype=np.uint8)
        if (
            len(offsets) != len(sources) + 1
            or (directory / "val.idx").stat().st_size != offsets.nbytes
            or offsets[0] != 0
            or offsets[-1] != len(tokens)
            or np.any(offsets[1:] <= offsets[:-1])
            or np.any(sources >= len(SOURCES))
            or np.any(tokens[offsets[1:] - 1] != EOS)
        ):
            raise ValueError("Invalid validation document boundaries or source IDs")
        counts = np.zeros(len(SOURCES), dtype=np.int64)
        np.add.at(counts, sources, np.diff(offsets).astype(np.int64))
        if dict(zip(SOURCES, counts, strict=True)) != val["tokens_by_source"]:
            raise ValueError("Per-source token counts disagree with the manifest")
        # Position zero has no predecessor. All other tokens, including EOS, are targets.
        counts[sources[0]] -= 1
        return cls(tokens, offsets[1:].astype(np.int64), sources, counts)

    def target_sources(self, start: int, stop: int) -> np.ndarray:
        """Input positions [start, stop) predict target positions [start+1, stop+1)."""
        doc_ids = np.searchsorted(self.ends, np.arange(start + 1, stop + 1), side="right")
        return self.sources[doc_ids]


@torch.inference_mode()
def batch_nll(model, tokens, seq_len, device, bf16):
    """Score len(tokens) - 1 targets, padding only the last causal input on the right."""
    chunk = torch.from_numpy(tokens.astype(np.int64)).to(device)
    targets = chunk[1:]
    inputs = F.pad(chunk[:-1], (0, -len(targets) % seq_len), value=EOS).view(-1, seq_len)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(inputs).flatten(0, 1)[: len(targets)]
    losses = F.cross_entropy(logits.float(), targets, reduction="none")
    return losses.cpu().numpy()


def accumulate(stats, losses, sources, prefix_length):
    """Each row holds count and summed NLL. The last row tracks the training-time prefix."""
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite validation loss")
    stats[:-1, 0] += np.bincount(sources, minlength=len(SOURCES))
    stats[:-1, 1] += np.bincount(sources, weights=losses, minlength=len(SOURCES))
    if prefix_length > 0:
        prefix = losses[:prefix_length]
        stats[-1, 0] += len(prefix)
        stats[-1, 1] += prefix.sum(dtype=np.float64)


def metrics(count, nll):
    loss = float(nll / count) if count else None
    return {
        "tokens": int(count),
        "nll_sum": float(nll),
        "loss": loss,
        "ppl": math.exp(loss) if loss is not None else None,
    }


def summarize(stats):
    domains = stats[:-1]
    return {
        "overall": metrics(*domains.sum(axis=0)),
        "by_source": {s: metrics(*row) for s, row in zip(SOURCES, domains, strict=True)},
        "training_prefix": metrics(*stats[-1]),
    }
