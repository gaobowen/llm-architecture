"""Shared selection of training and evaluation models, including legacy checkpoints."""

from importlib import import_module

from HySparse2 import HySparse2Config, HySparse2ForCausalLM

loom = import_module("HySparse2-Loom")
gr = import_module("HySparse2-GR")
qwen = import_module("Qwen3_8-mHC")
HYSPARSE_ARCHITECTURES = {
    "hysparse2": (HySparse2Config, HySparse2ForCausalLM),
    "hysparse2-gr": (gr.GRConfig, gr.GRForCausalLM),
    "hysparse2-hybrid-loom": (loom.HybridLoomConfig, loom.HybridLoomForCausalLM),
    "hysparse2-loom": (loom.LoomConfig, loom.LoomForCausalLM),
}
ARCHITECTURES = {
    **HYSPARSE_ARCHITECTURES,
    "qwen3.8-integral-mhc": (qwen.IntegralConfig, qwen.IntegralForCausalLM),
    "qwen3.8-kda-mhc": (qwen.KDAConfig, qwen.KDAForCausalLM),
    "qwen3.8-mhc": (qwen.Qwen38Config, qwen.Qwen38ForCausalLM),
}
