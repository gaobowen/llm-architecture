"""Paired free-generation comparison, changing only the first list separator."""

import torch

from evaluation.multitarget import TASKS, generation


class Separator:
    """Forward the original dynamic decoder with a two-token intervention.

    Depend only on already generated tokens, not correctness or answer positions.
    Every other step, including the rest of the list, uses the original logits.
    """

    def __init__(self, adapter, batch, tokenizer, device):
        self.adapter = adapter
        lengths = torch.tensor([ex.inputs for ex in batch], device=device)
        self.offset = lengths.min() - lengths
        self.apply = torch.tensor([ex.task in TASKS for ex in batch], device=device)

        def encode(s):
            return tokenizer.encode(s, add_special_tokens=False).ids

        digits = [encode(str(i)) for i in range(10)]
        if any(len(d) != 1 for d in digits) or len(encode(": ")) != 2 or len(encode(", ")) != 2:
            raise ValueError("Unexpected tokenization")
        self.digits = torch.tensor(digits, device=device).flatten()
        self.prefix = torch.tensor(encode(": "), device=device)
        self.sep = torch.tensor(encode(", "), device=device)
        self.changed = torch.zeros_like(self.apply)
        self.max_steps = max(ex.inputs for ex in batch) - min(ex.inputs for ex in batch) + 11
        self.step = 0

    def prefill(self, ids):
        return self.adapter.prefill(ids)

    def decode(self, ids, cache):
        logits, present = self.adapter.decode(ids, cache)
        if self.step < self.max_steps:
            predicted = logits.argmax(-1)
            pos = self.offset + self.step
            valid = torch.where(
                pos < 2,
                predicted == self.prefix[pos.clamp(0, 1)],
                (predicted[:, None] == self.digits).any(1),
            )
            self.apply &= (pos < 0) | (pos >= 9) | valid
            force = self.apply & (pos >= 9) & (pos < 11)
            value = self.sep[(pos - 9).clamp(0, 1)]
            self.changed |= force & (predicted != value)
            logits = logits.clone()
            # No other rows or logits are modified. Greedy argmax must remain finite.
            old = logits.gather(1, value[:, None]).squeeze(1)
            logits.scatter_(
                1, value[:, None], torch.where(force, torch.finfo(logits.dtype).max, old)[:, None]
            )
        self.step += 1
        return logits, present


def paired_batch(adapter, batch, tokenizer, device, bf16, archive):
    from scripts.evaluate_ruler import predict

    control = predict(adapter, tokenizer, batch, device, bf16)
    wrapper = Separator(adapter, batch, tokenizer, device)
    forced = predict(wrapper, tokenizer, batch, device, bf16)
    changed = wrapper.changed.tolist()
    eligible = wrapper.apply.tolist()
    results = []
    for i, (ex, base, new) in enumerate(zip(batch, control, forced, strict=True)):
        key = ex.task, ex.index
        item = {"task": ex.task, "index": ex.index, "target": key in archive}
        if key in archive:
            if not changed[i] and base != new:
                raise RuntimeError("Unchanged generation diverged")
            item.update(
                eligible=eligible[i],
                changed=changed[i],
                original_match=base["prediction"] == archive[key],
                free=generation(base["prediction"], ex.references),
                separator=generation(new["prediction"], ex.references),
            )
        results.append(item)
    return results
