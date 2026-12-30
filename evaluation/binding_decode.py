"""Decode a fixed-size ranking without knowing the requested count, values or keys."""

import torch

from evaluation.number_lists import reorder


def search_cost(slots=6, width=3):
    # Two separator tokens, one initial digit and six more digits for each beam.
    return slots * (2 + 1 + 6 * width)


@torch.inference_mode()
def ranked_numbers(adapter, tokenizer, prompts, device, bf16, *, width=3, slots=6):
    """Track beams only within a number. Reuse the winning path, including Loom state."""

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    vocabulary = [encode(str(i)) for i in range(10)]
    if any(len(ids) != 1 for ids in vocabulary) or not 1 <= width <= 10 or not 1 <= slots <= 6:
        raise ValueError("Need single-token digits, valid beam width and at most six slots")
    if not prompts or len(set(map(len, prompts))) != 1:
        raise ValueError("Expect equal length prompts")
    digits = torch.tensor(vocabulary, device=device).flatten()
    indices = torch.arange(10, device=device)
    batch = len(prompts)
    offset = torch.arange(batch, device=device)[:, None]
    seq = torch.tensor(prompts, device=device)
    used = []
    x = seq[:, -1:]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        cache = adapter.prefill(seq[:, :-1])
        for slot in range(slots):
            sep = encode(", " if slot else ": ")
            if len(sep) != 2:
                raise ValueError("Unexpected separator tokenization")
            # Advance over the last token and the first separator token. Both
            # forced tokens count against the same prediction budget.
            for token in sep:
                _, cache = adapter.decode(x, cache)
                x = seq.new_full((batch, 1), token)
            partial = seq.new_zeros(batch, 1)
            scores = torch.zeros(batch, 1, device=device)
            for j in range(7):
                logits, cache = adapter.decode(x, cache)
                prev = partial.shape[1]
                lp = logits.float().log_softmax(-1)[:, digits].view(batch, prev, 10)
                candidates = scores[:, :, None] + lp
                if used and j == 6:
                    done = torch.stack(used, dim=1)
                    completed = partial[:, :, None] * 10 + indices
                    duplicate = (completed[:, :, :, None] == done[:, None, None, :]).any(-1)
                    candidates.masked_fill_(duplicate, -torch.inf)
                # After the seventh digit, collapse to one path per prompt.
                scores, choice = candidates.flatten(1).topk(1 if j == 6 else width, dim=1)
                parent = choice // 10
                partial = partial.gather(1, parent) * 10 + choice % 10
                x = digits[choice % 10].reshape(-1, 1)
                cache = reorder(cache, (parent + offset * prev).flatten())
            if not torch.isfinite(scores).all():
                raise ValueError("No finite number")
            used.append(partial[:, 0])
    return [[f"{n:07d}" for n in row] for row in torch.stack(used, dim=1).tolist()]
