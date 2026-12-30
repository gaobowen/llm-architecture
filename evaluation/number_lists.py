"""Format-only controlled decoding. No reference values or positions enter search."""

import torch

from evaluation.multitarget import expand_cache

SEARCHES = ("greedy", "beam", "unique")


def reorder(cache, parents):
    def select(t):
        return t.index_select(0, parents)

    def pairs(xs):
        return tuple((select(k), select(v)) for k, v in xs)

    extra = {}
    if hasattr(cache, "previous"):
        extra["previous"] = tuple(map(select, cache.previous))
    return type(cache)(pairs(cache.self_kv), pairs(cache.cross_kv), **extra)


@torch.inference_mode()
def generate_lists(adapter, tokenizer, prompt, device, bf16):
    """Commit one seven-digit number at a time, with width 1, 4 and 4 (no repeats)."""

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    width = 4
    arms = len(SEARCHES)
    vocab = [encode(str(i)) for i in range(10)]
    if any(len(x) != 1 for x in vocab):
        raise ValueError("Digits must be single tokens")
    digits = torch.tensor(vocab, device=device).flatten()
    prefix = torch.tensor([encode(prompt)], device=device)
    history = prefix.new_empty(arms, 0)
    numbers = []
    offsets = torch.arange(arms, device=device)[:, None] * width
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        common = expand_cache(adapter.prefill(prefix), arms * width)
        for slot in range(4):
            sep = prefix.new_tensor(encode(", " if slot else ": ")).expand(arms, -1)
            history = torch.cat((history, sep), dim=1)
            x = history.repeat_interleave(width, dim=0)
            cache = common
            scores = torch.full((arms, width), -torch.inf, device=device)
            scores[:, 0] = 0
            partial = prefix.new_zeros(arms, width)
            for step in range(7):
                logits, present = adapter.decode(x, cache)
                # Score under the original full vocabulary before applying constraints.
                lp = logits.float().log_softmax(-1)[:, digits].view(arms, width, 10)
                candidates = scores[:, :, None] + lp
                if numbers and step == 6:
                    used = torch.stack(numbers, dim=1)[-1]
                    ids = partial[-1, :, None] * 10 + torch.arange(10, device=device)
                    candidates[-1].masked_fill_((ids[:, :, None] == used).any(-1), -torch.inf)
                scores, choices = candidates.flatten(1).topk(width, dim=1)
                scores[0, 1:] = -torch.inf
                parent = choices // 10
                partial = partial.gather(1, parent) * 10 + choices % 10
                if step != 6:
                    x = digits[choices % 10].reshape(-1, 1)
                    cache = reorder(present, (parent + offsets).flatten())
            if not torch.isfinite(scores[:, 0]).all():
                raise ValueError("No finite candidate")
            best = partial[:, 0]
            numbers.append(best)
            places = prefix.new_tensor([10**i for i in reversed(range(7))])
            history = torch.cat((history, digits[(best[:, None] // places) % 10]), dim=1)
    values = torch.stack(numbers, dim=1).tolist()
    return {name: [f"{n:07d}" for n in row] for name, row in zip(SEARCHES, values, strict=True)}


def score_lists(outputs, refs):
    result = {}
    for name, numbers in outputs.items():
        if len(numbers) != 4 or (name == "unique" and len(set(numbers)) != 4):
            raise ValueError("Invalid search output")
        result[name] = {
            "hits": len(set(refs).intersection(numbers)),
            "repeated": len(set(numbers)) < 4,
            "slots": [refs.index(v) if v in refs else -1 for v in numbers],
        }
    return result
