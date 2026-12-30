"""Greedy causal generation without ever feeding prompt padding to the model."""

from dataclasses import dataclass

import torch

from HySparse2.decode import StaticDecoder


@dataclass
class Completion:
    tokens: list[int]
    finish_reason: str


@torch.inference_mode()
def generate(
    adapter, prompts, max_new_tokens, device, *, eos, stops=(), bf16=False, cuda_graph=False
):
    """Return only new tokens. Stop token sequences and EOS are excluded.

    Process the shortest common *length* in one pass. For longer rows, teacher-force
    the remaining prompt before generating. Each row has its own generation budget.
    This avoids changing the position or attention masks of shorter examples.
    """
    if not prompts or not all(len(p) for p in prompts) or max_new_tokens < 1:
        raise ValueError("Expected nonempty prompts and a positive generation budget")
    stops = [list(stop) for stop in stops]
    if any(not s for s in stops):
        raise ValueError("Stop sequences must be nonempty")
    common = min(map(len, prompts))
    batch = torch.tensor([p[:common] for p in prompts], device=device, dtype=torch.long)
    out = [Completion([], "") for _ in prompts]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        cache = adapter.prefill(batch[:, :-1]) if common > 1 else None
        decoder = None
        if cuda_graph:
            if cache is None:
                raise ValueError("Graph decoding requires at least two prompt tokens per row")
            decoder = StaticDecoder(
                adapter.model, cache, max(map(len, prompts)) + max_new_tokens - 1
            )
            del cache
        inputs = batch[:, -1:]
        for pos in range(common, max(map(len, prompts)) + max_new_tokens):
            if decoder is None:
                logits, cache = adapter.decode(inputs, cache)
            else:
                logits = decoder.decode(inputs)
            top, token = logits.max(-1)
            selected = token.masked_fill(~torch.isfinite(top), -1).tolist()
            if -1 in selected:
                raise ValueError("Non-finite next-token logits")
            next_ids = []
            for prompt, row, value in zip(prompts, out, selected, strict=True):
                if pos < len(prompt):
                    next_ids.append(prompt[pos])
                    continue
                if not row.finish_reason:
                    if value == eos:
                        row.finish_reason = "eos"
                    else:
                        row.tokens.append(value)
                        for stop in stops:
                            if row.tokens[-len(stop) :] == stop:
                                del row.tokens[-len(stop) :]
                                row.finish_reason = "stop"
                                break
                        if len(row.tokens) == max_new_tokens:
                            row.finish_reason = "length"
                next_ids.append(eos if row.finish_reason else value)
            if all(row.finish_reason for row in out):
                break
            inputs = torch.tensor(next_ids, device=device, dtype=torch.long)[:, None]
    return out
