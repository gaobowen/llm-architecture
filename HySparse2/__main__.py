"""Inspect the architecture without allocating model weights."""

import argparse
from dataclasses import replace

import torch

from .config import HySparse2Config
from .model import HySparse2ForCausalLM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="Inspect the small test model")
    parser.add_argument("--residual-mode", choices=("mhc_identity", "mhc", "standard"))
    parser.add_argument("--verbose", action="store_true", help="Show the PyTorch module tree")
    args = parser.parse_args()
    cfg = HySparse2Config.tiny() if args.tiny else HySparse2Config()
    if args.residual_mode is not None:
        cfg = replace(cfg, residual_mode=args.residual_mode)
    with torch.device("meta"):
        model = HySparse2ForCausalLM(cfg)
    n = cfg.self_window_layers
    print(
        f"HySparse2 | {cfg.num_layers} layers | {sum(p.numel() for p in model.parameters()):,} parameters"
    )
    print(f"  Embedding       {cfg.vocab_size:,} x {cfg.hidden_size}")
    print(f"  Self-decoder    {n} SWA -> 1 full -> {n} SWA")
    print(
        f"  Cross-decoder   {cfg.num_cross_blocks} x (1 anchor -> {cfg.sparse_layers_per_block} sparse)"
    )
    print(f"  MQA             {cfg.num_heads} Q heads, 1 KV head, head dim {cfg.head_dim}")
    print(f"  Selection       {cfg.window_size} local + {cfg.top_k} global tokens")
    print(f"  Dense SwiGLU    intermediate size {cfg.intermediate_size}")
    print(f"  Residual        {cfg.residual_mode}, streams = {cfg.num_streams}")
    if cfg.residual_mode == "mhc":
        print(f"  Sinkhorn        {cfg.sinkhorn_iterations} iterations")
    print(f"  LM head         tied embeddings = {cfg.tie_word_embeddings}")
    if args.verbose:
        print(model)


if __name__ == "__main__":
    main()
