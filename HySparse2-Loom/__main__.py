"""Inspect both backbones and the Loom parameter budget without allocating weights."""

import argparse

import torch

from HySparse2 import HySparse2Config, HySparse2ForCausalLM

from .model import LoomConfig, LoomForCausalLM


def count(model):
    return sum(p.numel() for p in model.parameters())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    cfg = LoomConfig.tiny() if args.tiny else LoomConfig()
    baseline = HySparse2Config.tiny() if args.tiny else HySparse2Config()
    with torch.device("meta"):
        model = LoomForCausalLM(cfg)
        ref = HySparse2ForCausalLM(baseline)
    print(f"HySparse2-Loom   {count(model):,} parameters ({count(model) / count(ref) - 1:+.4%})")
    print(f"HySparse2        {count(ref):,} parameters")
    print(f"Layers           {cfg.num_layers}, {cfg.num_heads} Q heads, 1 KV head")
    print(f"Selection        {cfg.window_size} local + {cfg.top_k} distant positions")
    print(f"Streams          vector {cfg.hidden_size}, matrix {cfg.memory_slots} x {cfg.head_dim}")
    print(
        f"FFN widths       X {cfg.intermediate_size}, M {cfg.memory_intermediate_size}, last X {cfg.last_intermediate_size}"
    )
    print(
        f"Shift history    {cfg.num_layers * cfg.memory_slots * cfg.head_dim:,} elements per sequence"
    )
    if args.verbose:
        print(model)


if __name__ == "__main__":
    main()
