"""Dense Qwen3.8-style text backbone with four-stream mHC."""

from .integral import IntegralConfig, IntegralForCausalLM
from .model import Qwen38Config, Qwen38ForCausalLM

__all__ = ["IntegralConfig", "IntegralForCausalLM", "Qwen38Config", "Qwen38ForCausalLM"]
