"""Adapters supply checkpoint metadata and map input IDs to unshifted logits."""

from .hysparse2 import HybridLoomAdapter, HySparse2Adapter, LoomAdapter

ADAPTERS = {cls.architecture: cls for cls in (HySparse2Adapter, LoomAdapter, HybridLoomAdapter)}
