"""HySparse2 with Loom connections, loaded by the shared architecture registry."""

from .model import LoomCache, LoomConfig, LoomForCausalLM

__all__ = ["LoomCache", "LoomConfig", "LoomForCausalLM"]
