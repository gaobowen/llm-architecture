"""Dense Qwen3.8-style text backbone with four-stream mHC."""

from .integral import IntegralConfig, IntegralForCausalLM
from .kda import KDAConfig, KDAForCausalLM
from .model import Qwen38Config, Qwen38ForCausalLM

__all__ = [
    "IntegralConfig",
    "IntegralForCausalLM",
    "KDAConfig",
    "KDAForCausalLM",
    "Qwen38Config",
    "Qwen38ForCausalLM",
]
