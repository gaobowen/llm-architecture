"""Read a native training checkpoint without restoring optimizers or RNG state."""

from contextlib import ExitStack
from pathlib import Path

import torch

from HySparse2 import HySparse2Config, HySparse2ForCausalLM


class HySparse2Adapter:
    def __init__(self, checkpoint: Path, device: torch.device):
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        config = state["config"]
        self.step = state["step"]
        self.manifest_sha256 = config["manifest_sha256"]
        self.seq_len = config["layout"]["seq_len"]
        self.batch_size = config["layout"]["batch_size"]
        self.prefix_tokens = (
            self.seq_len * self.batch_size * config["layout"]["world_size"] * config["eval_batches"]
        )
        cfg = HySparse2Config(**config["model"])
        with torch.device("meta"):
            model = HySparse2ForCausalLM(cfg)
        model.load_state_dict(state["model"], strict=True, assign=True)
        # assign=True creates distinct Parameter objects even for tied weights.
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        self.model = model.eval().to(device)

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs).logits

    @torch.inference_mode()
    def mqar(self, inputs: torch.Tensor, suffix: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return next-token logits and the exact distant indices passed to sparse layers."""
        cache = self.model.prefill(inputs[:, :-suffix])
        selected = []
        window = self.model.config.window_size

        def observe(module, args, output):
            selected.append(output[1][:, ::2, window:])

        blocks = self.model.model.cross_decoder
        with ExitStack() as hooks:
            for block in blocks:
                hooks.enter_context(block.anchor.register_forward_hook(observe))
            logits = self.model(inputs[:, -suffix:], cache=cache).logits
        if len(selected) != len(blocks):
            raise RuntimeError("Expected one selection per anchor")
        return logits[:, ::2], torch.stack(selected)
