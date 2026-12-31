"""Adapters supply checkpoint metadata and map input IDs to unshifted logits."""

from .hysparse2 import (
    GRAdapter,
    HybridLoomAdapter,
    HySparse2Adapter,
    LoomAdapter,
    Qwen38Adapter,
    Qwen38IntegralAdapter,
    Qwen38KDAAdapter,
)

HYSPARSE_ADAPTERS = {
    cls.architecture: cls for cls in (HySparse2Adapter, LoomAdapter, HybridLoomAdapter, GRAdapter)
}
ADAPTERS = {
    **HYSPARSE_ADAPTERS,
    Qwen38Adapter.architecture: Qwen38Adapter,
    Qwen38KDAAdapter.architecture: Qwen38KDAAdapter,
    Qwen38IntegralAdapter.architecture: Qwen38IntegralAdapter,
}
