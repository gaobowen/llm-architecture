"""Inference-only single-token decoding with fixed addresses and a device-side cursor."""

import torch


class StaticKV:
    """Absolute slots for full/bridge attention, circular slots for local attention."""

    def __init__(self, template, capacity, position, *, local):
        self.position = position
        self.local = local
        self.capacity = capacity
        self.pair = tuple(t.new_zeros(t.size(0), capacity, t.size(2)) for t in template)

    def __getitem__(self, index):
        return self.pair[index]

    def reset(self, source, length):
        if self.local:
            # Prefix position zero need not coincide with the oldest visible KV.
            slots = torch.arange(length - source[0].size(1), length, device=self.position.device)
            slots = slots % self.capacity
        for dest, src in zip(self.pair, source, strict=True):
            if self.local:
                dest.index_copy_(1, slots, src)
            else:
                dest[:, :length].copy_(src)

    def append(self, pair):
        slot = self.position % self.capacity if self.local else self.position
        for dest, src in zip(self.pair, pair, strict=True):
            dest.index_copy_(1, slot, src)
        return self.pair

    def indices(self):
        pos = self.position - torch.arange(self.capacity, device=self.position.device)
        slots = (pos % self.capacity).masked_fill(pos < 0, -1)
        return slots.expand(self.pair[0].size(0), 1, -1)


class StaticDecoder:
    """Reusable decoder for a fixed batch and maximum length. Logits alias the graph output.

    Use an eval model and the same precision context for prefill, construction and decode.
    reset() starts another request without capturing again. No replay reads a host position.
    """

    @torch.inference_mode()
    def __init__(self, model, prefix, capacity, *, cuda_graph=True):
        if model.training or capacity <= prefix.length:
            raise ValueError("Expected an eval model and room for at least one decode step")
        cfg = model.config
        self.model = model
        self.capacity = capacity
        template = prefix.cross_kv[0][0]
        self.device = template.device
        self.inputs = torch.zeros((template.size(0), 1), device=self.device, dtype=torch.long)
        self.position = torch.zeros(1, device=self.device, dtype=torch.long)
        self.self_kv = tuple(
            StaticKV(
                pair,
                cfg.window_size if i != cfg.self_window_layers else capacity,
                self.position,
                local=i != cfg.self_window_layers,
            )
            for i, pair in enumerate(prefix.self_kv)
        )
        self.cross_kv = tuple(
            StaticKV(pair, capacity, self.position, local=False) for pair in prefix.cross_kv
        )
        self.previous = tuple(torch.empty_like(t) for t in getattr(prefix, "previous", ()))
        self.graph = None
        self.reset(prefix)
        if cuda_graph:
            if self.device.type != "cuda":
                raise ValueError("CUDA Graph requires CUDA")
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._step()
                        self.reset(prefix)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.logits = self._step()
                self.reset(prefix)

    @property
    def length(self):
        return self.position

    @property
    def cache_bytes(self):
        """KV and optional Loom memory only, excluding model and graph workspace."""
        return sum(t.nbytes for kv in (*self.self_kv, *self.cross_kv) for t in kv.pair) + sum(
            t.nbytes for t in self.previous
        )

    @torch.inference_mode()
    def reset(self, prefix):
        length = prefix.length
        first = prefix.cross_kv[0][0]
        if (
            length >= self.capacity
            or first.size(0) != self.inputs.size(0)
            or first.device != self.device
            or first.dtype != self.cross_kv[0][0].dtype
        ):
            raise ValueError("Incompatible prefix for static decoder")
        for dest, src in zip(self.self_kv, prefix.self_kv, strict=True):
            dest.reset(src, length)
        for dest, src in zip(self.cross_kv, prefix.cross_kv, strict=True):
            dest.reset(src, length)
        for dest, src in zip(self.previous, getattr(prefix, "previous", ()), strict=True):
            dest.copy_(src)
        self.position.fill_(length)
        self.remaining = self.capacity - length

    def _step(self):
        result = self.model(self.inputs, cache=self, use_cache=True, last_token_only=True)
        # Each Shift reads the preceding token's input memory before it is replaced.
        for dest, src in zip(self.previous, getattr(result.cache, "previous", ()), strict=True):
            dest.copy_(src)
        self.position.add_(1)
        return result.logits[:, -1]

    @torch.inference_mode()
    def decode(self, token):
        if not self.remaining:
            raise ValueError("Static cache capacity exhausted")
        if (
            token.shape != self.inputs.shape
            or token.device != self.device
            or token.dtype != torch.long
        ):
            raise ValueError("Expected one int64 token per row on the model device")
        self.inputs.copy_(token)
        self.remaining -= 1
        if self.graph is None:
            return self._step()
        self.graph.replay()
        return self.logits
