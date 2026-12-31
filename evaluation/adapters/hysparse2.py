"""Read a native training checkpoint without restoring optimizers or RNG state."""

from contextlib import ExitStack
from pathlib import Path

import torch

from scripts.architectures import ARCHITECTURES


class NativeAdapter:
    architecture: str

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
        if config.get("architecture", "hysparse2") != self.architecture:
            raise ValueError("Checkpoint architecture does not match --adapter")
        config_cls, model_cls = ARCHITECTURES[self.architecture]
        cfg = config_cls(**config["model"])
        with torch.device("meta"):
            model = model_cls(cfg)
        model.load_state_dict(state["model"], strict=True, assign=True)
        # assign=True creates distinct Parameter objects even for tied weights.
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        self.model = model.eval().to(device)

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs).logits

    def scoring_logits(self, inputs, prefix, positions):
        """Prefill unscored history and project only positions with a target."""
        cache = self.prefill(inputs[:, :prefix]) if prefix else None
        hidden, _ = self.model.model(inputs[:, prefix:], cache=cache)
        return self.model.lm_head(hidden[positions])

    def prefill(self, inputs):
        return self.model.prefill(inputs)

    def decode(self, inputs, cache):
        result = self.model(inputs, cache=cache, use_cache=True, last_token_only=True)
        return result.logits[:, -1], result.cache


class Qwen38IntegralAdapter(NativeAdapter):
    architecture = "qwen3.8-integral-mhc"


class Qwen38KDAAdapter(NativeAdapter):
    architecture = "qwen3.8-kda-mhc"


class Qwen38Adapter(NativeAdapter):
    architecture = "qwen3.8-mhc"


class HySparse2Adapter(NativeAdapter):
    architecture = "hysparse2"

    @torch.inference_mode()
    def mqar(
        self, inputs: torch.Tensor, suffix: int, *, cached: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return next-token logits and the exact distant indices passed to sparse layers."""
        selected = []
        window = self.model.config.window_size
        cache = None
        if cached:
            cache = self.model.prefill(inputs[:, :-suffix])
            inputs = inputs[:, -suffix:]

        def observe(module, args, output):
            # Release the full index tensor once the block finishes.
            selected.append(output[1][:, -suffix::2, window:].clone())

        blocks = self.model.model.cross_decoder
        with ExitStack() as hooks:
            for block in blocks:
                hooks.enter_context(block.anchor.register_forward_hook(observe))
            hidden, _ = self.model.model(inputs, cache=cache)
        if len(selected) != len(blocks):
            raise RuntimeError("Expected one selection per anchor")
        # The vocabulary projection is position-wise. Skip non-query logits at long lengths.
        return self.model.lm_head(hidden[:, -suffix::2]), torch.stack(selected)


class LoomAdapter(HySparse2Adapter):
    architecture = "hysparse2-loom"


class HybridLoomAdapter(HySparse2Adapter):
    architecture = "hysparse2-hybrid-loom"


class GRAdapter(HySparse2Adapter):
    architecture = "hysparse2-gr"
