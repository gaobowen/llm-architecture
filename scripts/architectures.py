"""Shared selection of training and evaluation models, including legacy checkpoints."""

from importlib import import_module

from HySparse2 import HySparse2Config, HySparse2ForCausalLM

loom = import_module("HySparse2-Loom")
ARCHITECTURES = {
    "hysparse2": (HySparse2Config, HySparse2ForCausalLM),
    "hysparse2-hybrid-loom": (loom.HybridLoomConfig, loom.HybridLoomForCausalLM),
    "hysparse2-loom": (loom.LoomConfig, loom.LoomForCausalLM),
}
