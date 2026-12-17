"""Disjoint Muon / AdamW groups and a step-indexed warmup-stable-decay schedule."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from .model import HySparse2ForCausalLM


def build_optimizers(
    model: HySparse2ForCausalLM, lr: float = 1e-3, weight_decay: float = 0.1
) -> tuple[torch.optim.Muon, torch.optim.AdamW]:
    """Call on the unwrapped model. Only backbone linear projections use Muon."""
    projections = {
        module.weight for module in model.model.modules() if isinstance(module, nn.Linear)
    }
    # parameters() deduplicates the tied embedding and output weight. Keep a
    # deterministic traversal order for optimizer state_dict save and restore.
    matrices, auxiliary = [], []
    for p in model.parameters():
        if p.requires_grad:
            (matrices if p in projections else auxiliary).append(p)
    muon = torch.optim.Muon(
        matrices,
        lr=lr,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        weight_decay=weight_decay,
        adjust_lr_fn="match_rms_adamw",
    )
    # Includes all mHC parameters, even the rectangular read/write projections.
    adamw = torch.optim.AdamW(auxiliary, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    return muon, adamw


@dataclass(frozen=True)
class WSD:
    """One-based optimizer steps. The last decay update uses the requested floor."""

    total_steps: int
    warmup_steps: int
    decay_steps: int
    peak_lr: float = 1e-3
    min_lr_ratio: float = 0.1

    def __post_init__(self) -> None:
        if self.total_steps < 1 or self.warmup_steps < 0 or self.decay_steps < 0:
            raise ValueError("WSD requires positive total steps and nonnegative phase lengths")
        if max(1, self.warmup_steps) + self.decay_steps > self.total_steps:
            raise ValueError("WSD needs room to reach peak LR before decay")
        if not math.isfinite(self.peak_lr) or self.peak_lr <= 0 or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("Expected positive finite peak LR and min_lr_ratio in [0, 1]")

    def lr_at(self, step: int) -> float:
        if not 1 <= step <= self.total_steps:
            raise ValueError("Step must be in [1, total_steps]")
        if step <= self.warmup_steps:
            return self.peak_lr * (step / self.warmup_steps)
        decay_start = self.total_steps - self.decay_steps
        if step <= decay_start:
            return self.peak_lr
        progress = (step - decay_start) / self.decay_steps
        remaining = 0.5 * (1 + math.cos(math.pi * progress))
        return self.peak_lr * (self.min_lr_ratio + (1 - self.min_lr_ratio) * remaining)
