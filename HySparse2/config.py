"""Dense HySparse2 experiment sizes. All lengths are in tokens."""

from dataclasses import dataclass
from typing import ClassVar, Literal


@dataclass(frozen=True)
class HySparse2Config:
    _residual_modes: ClassVar[tuple[str, ...]] = ("mhc_identity", "mhc", "standard")
    vocab_size: int = 49_152
    hidden_size: int = 1024
    intermediate_size: int = 2560
    num_heads: int = 8
    head_dim: int = 128
    # Self-decoder: N local layers, one full layer, another N local layers.
    self_window_layers: int = 5
    # Cross-decoder: each block starts with its own full-attention anchor.
    num_cross_blocks: int = 2
    sparse_layers_per_block: int = 5
    window_size: int = 128
    top_k: int = 1024
    rope_dim: int = 64
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6
    query_chunk_size: int = 128
    key_chunk_size: int = 1024
    tie_word_embeddings: bool = True
    residual_mode: Literal["mhc_identity", "mhc", "standard"] = "mhc_identity"
    mhc_streams: int = 4
    sinkhorn_iterations: int = 20

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_heads",
            "head_dim",
            "num_cross_blocks",
            "sparse_layers_per_block",
            "window_size",
            "query_chunk_size",
            "key_chunk_size",
            "norm_eps",
            "rope_theta",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.self_window_layers < 0 or self.top_k < 0:
            raise ValueError("self_window_layers and top_k must be nonnegative")
        if self.rope_dim % 2 or not 0 < self.rope_dim <= self.head_dim:
            raise ValueError("rope_dim must be positive, even and at most head_dim")
        if self.residual_mode not in self._residual_modes:
            raise ValueError(f"residual_mode must be one of {self._residual_modes}")
        if self.mhc_streams < 2:
            raise ValueError("mhc_streams must be at least 2")
        if self.sinkhorn_iterations < 1:
            raise ValueError("sinkhorn_iterations must be positive")

    @property
    def num_streams(self) -> int:
        return 1 if self.residual_mode == "standard" else self.mhc_streams

    @property
    def num_layers(self) -> int:
        return (
            2 * self.self_window_layers
            + 1
            + self.num_cross_blocks * (1 + self.sparse_layers_per_block)
        )

    @classmethod
    def tiny(cls, *, vocab_size: int = 49_152) -> "HySparse2Config":
        """Exercise both levels of sharing and actual sparsity with short test sequences."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=128,
            intermediate_size=320,
            num_heads=4,
            head_dim=32,
            self_window_layers=1,
            num_cross_blocks=2,
            sparse_layers_per_block=2,
            window_size=8,
            top_k=16,
            rope_dim=16,
            query_chunk_size=32,
            key_chunk_size=64,
        )
