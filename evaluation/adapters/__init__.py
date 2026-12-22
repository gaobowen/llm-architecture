"""Adapters supply checkpoint metadata and map input IDs to unshifted logits."""

from .hysparse2 import HySparse2Adapter

ADAPTERS = {"hysparse2": HySparse2Adapter}
