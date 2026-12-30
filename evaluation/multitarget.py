"""RULER four-number probes. Only the diagnostic suffix is instrumented."""

import math
import re
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

from HySparse2.attention import select_indices, selected_attention

TASKS = ("niah_multivalue", "niah_multiquery")
MODES = ("clean", "include", "boost", "remove")
# [last prompt token, colon, space, digits x7, comma, space, digits x7].
# Queries at offsets 2 and 11 predict each number's first digit.
STARTS = (2, 11)


def encode_probe(example, tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    refs = example.references
    if len(refs) != 4 or len(set(refs)) != 4 or not all(re.fullmatch(r"[0-9]{7}", x) for x in refs):
        raise ValueError("Expected four distinct seven-digit references")
    prompt = encode(example.prompt)
    if len(prompt.ids) != example.inputs:
        raise ValueError("Prompt length mismatch")
    digits, positions = [], []
    for ref in refs:
        if example.prompt.count(ref) != 1:
            raise ValueError("Nonunique evidence")
        start = example.prompt.index(ref)
        pos = [prompt.char_to_token(start + j) for j in range(7)]
        ids = encode(ref).ids
        if pos != list(range(pos[0], pos[0] + 7)) or ids != [prompt.ids[k] for k in pos]:
            raise ValueError("Evidence is not seven single-token digits")
        digits.append(ids)
        positions.append(pos)
    pairs = []
    for i, first in enumerate(refs):
        for j, second in enumerate(refs):
            suffix = [prompt.ids[-1], *encode(f": {first}, {second}").ids]
            if len(suffix) != 19 or suffix[3:10] != digits[i] or suffix[12:] != digits[j]:
                raise ValueError("Unexpected probe tokenization")
            pairs.append(suffix)
    return prompt.ids[:-1], pairs, positions


def generation(text, refs):
    """Keep official substring hits separate from standalone seven-digit outputs."""
    matches = list(re.finditer(r"(?<![0-9])[0-9]{7}(?![0-9])", text))
    values = [m.group() for m in matches]
    correct = [refs.index(v) for v in values if v in refs]
    first = refs.index(values[0]) if values and values[0] in refs else -1
    after = text[matches[0].end() :].lstrip() if matches else ""
    return {
        "hits": sum(x in text for x in refs),
        "distinct": len(set(correct)),
        "first": first,
        "prefix": text.startswith(": "),
        "comma": after.startswith(","),
        "period": after.startswith("."),
        "repeated": len(correct) > len(set(correct)),
        "repeat_only": len(correct) > 1 and len(set(correct)) == 1,
        "numbers": len(values),
    }


def force_positions(ids, positions, window):
    """Reserve missing evidence at the expense of the lowest ranked non-evidence.

    The caller supplies only history positions. No duplicates, reordering of
    surviving keys or changes to the newest-first local window.
    """
    matches = ids.unsqueeze(-1) == positions
    missing = ~matches.any(-2)
    order = missing.int().argsort(dim=-1, descending=True)
    replacements = positions[order]
    far = ids[..., window:]
    eligible = ~matches[..., window:, :].any(-1)
    if far.size(-1) < 2 * positions.numel():
        raise ValueError("Insufficient distant slots")
    rank = torch.arange(far.size(-1), device=far.device)
    slots = (rank + 1).masked_fill(~eligible, 0).topk(positions.numel()).indices
    active = rank[: positions.numel()] < missing.sum(-1, keepdim=True)
    new = torch.where(active, replacements, far.gather(-1, slots))
    out = ids.clone()
    out[..., window:].scatter_(-1, slots, new)
    return out


def sparse_read(q, k, v, ids, sink, mask, mode):
    """Match _selected_chunk (including the sink); retain pre-value probabilities."""
    batch = torch.arange(q.size(0), device=q.device)[:, None, None]
    keys, values = k[batch, ids], v[batch, ids]
    scores = (q @ keys.transpose(-1, -2)) * (q.size(-1) ** -0.5)
    scores.masked_fill_(ids[:, :, None, :] < 0, -torch.inf)
    if mode == "remove":
        scores.masked_fill_(mask[:, :, None, :], -torch.inf)
    elif mode == "boost":
        scores = scores + mask[:, :, None, :].to(scores.dtype) * math.log(4)
    bias = sink.to(scores.dtype)[None, None, :, None].expand(*scores.shape[:-1], 1)
    weights = torch.cat((scores, bias), dim=-1).softmax(-1, dtype=torch.float32)[..., :-1]
    return weights.to(values.dtype) @ values, weights


class Probe:
    """Capture two full anchors and their downstream sparse reads, scoped to one forward."""

    def __init__(self, positions, mode, verify=False):
        self.pos = positions
        self.mode = mode
        self.verify = verify
        self.coverage = []
        self.anchor_mass = []
        self.sparse_mass = []
        self.digit_mass = []
        self.calls = 0
        if mode not in MODES:
            raise ValueError(mode)

    def select(self, q, k, cfg, position=None):
        ids = select_indices(q, k, cfg, position)
        if self.mode in ("include", "boost"):
            ids = force_positions(ids, self.pos.flatten(), cfg.window_size)
        # Mark all original digits, never the teacher-forced copies in the suffix.
        lookup = ids.new_zeros(k.size(1))
        lookup[self.pos] = torch.arange(1, 5, device=ids.device)[:, None]
        self.labels = lookup[ids]
        self.distant = self.labels > 0
        self.distant[..., : cfg.window_size] = False
        self.shared = ids
        if self.mode == "clean":
            # First slot once, then the second slot after each of four possible first values.
            self.rows = ids.new_tensor([0, 0, 4, 8, 12])
            self.cols = ids.new_tensor([2, 11, 11, 11, 11])
            self.entry = ids[self.rows, self.cols]
            self.coverage.append((self.entry[..., None, None] == self.pos).any(1))
            self.groups = self.labels[self.rows, self.cols, :, None] == torch.arange(
                1, 5, device=ids.device
            )
            # Five individual rows only. Exclude future suffix keys from each denominator.
            with torch.autocast(q.device.type, enabled=False):
                queries = q[self.rows, self.cols].float()
                scores = (queries @ k[self.rows].float().transpose(-1, -2)) * (q.size(-1) ** -0.5)
                last = k.size(1) - q.size(1) + self.cols
                future = torch.arange(k.size(1), device=k.device) > last[:, None]
                weights = scores.masked_fill(future[:, None, :], -torch.inf).softmax(-1)
                self.anchor_mass.append(weights[..., self.pos].sum(-1).mean(1))
            lanes = torch.arange(16, device=ids.device)
            # For a candidate, how much attention goes to its next original digit?
            targets = torch.stack((self.pos[lanes // 4], self.pos[lanes % 4]), 1)
            self.steps = ids.new_tensor(STARTS)[:, None] + torch.arange(7, device=ids.device)
            self.match = ids[:, self.steps] == targets[..., None]
        if self.verify:
            assert (ids >= 0).all()
            if self.mode in ("include", "boost"):
                assert (ids.unsqueeze(-1) == self.pos.flatten()).any(-2).all()
        return ids

    def read(self, q, k, v, indices, sink, cfg):
        if indices.size(-1) <= cfg.window_size:
            return selected_attention(q, k, v, indices, sink, cfg)
        if indices is not self.shared:
            raise RuntimeError("Sparse layer did not reuse anchor indices")
        self.calls += 1
        result, w = sparse_read(q, k, v, indices, sink, self.distant, self.mode)
        if self.mode == "clean":
            if self.verify and not torch.equal(
                result, selected_attention(q, k, v, indices, sink, cfg)
            ):
                raise RuntimeError("Clean sparse probe changed the layer output")
            row = w[self.rows, self.cols].mean(1)
            self.sparse_mass.append((row[..., None] * self.groups).sum(1))
            self.digit_mass.append((w.mean(2)[:, self.steps] * self.match).sum(-1).mean(-1))
        return result

    @contextmanager
    def install(self, model):
        # Each torchrun worker owns a single model, with no concurrent forwards.
        module = import_module(type(model.model).__module__)
        with (
            patch.object(module, "select_indices", self.select),
            patch.object(module, "selected_attention", self.read),
        ):
            yield
        if self.calls != 2 * model.config.sparse_layers_per_block:
            raise RuntimeError("Unexpected sparse depth")

    def traces(self):
        # Preserve the two anchor groups and the individual sparse layers.
        return {
            "coverage": torch.stack(self.coverage).int().tolist(),
            "anchor": torch.stack(self.anchor_mass).tolist(),
            "sparse": torch.stack(self.sparse_mass).tolist(),
            "digit": torch.stack(self.digit_mass).mean(0).tolist(),
        }


def expand_cache(cache, n):
    def expand(t):
        return t.expand(n, *t.shape[1:])

    def pairs(items):
        return tuple((expand(k), expand(v)) for k, v in items)

    extra = {}
    if hasattr(cache, "previous"):
        extra["previous"] = tuple(map(expand, cache.previous))
    return type(cache)(pairs(cache.self_kv), pairs(cache.cross_kv), **extra)


def scores(logits, pairs):
    # The probability of a complete number, and whether every next-token
    # argmax equals its corresponding digit (equivalent to exact greedy match).
    indices = pairs.new_tensor(STARTS)[:, None] + torch.arange(7, device=pairs.device)
    target = pairs[:, indices + 1]
    logp = logits.float().log_softmax(-1)
    value = logp[:, indices].gather(-1, target[..., None]).squeeze(-1).sum(-1)
    greedy = logits.argmax(-1)
    exact = (greedy[:, indices] == target).all(-1)
    comma = pairs[0, 10]
    if not torch.isfinite(value).all():
        raise ValueError("Non-finite log likelihood")
    return {
        "first_lp": value[::4, 0].tolist(),
        "second_lp": value[:, 1].view(4, 4).tolist(),
        "first_hit": exact[::4, 0].tolist(),
        "second_hit": exact[:, 1].view(4, 4).tolist(),
        "comma": (greedy[::4, 9] == comma).tolist(),
        "space": (greedy[::4, 10] == pairs[0, 11]).tolist(),
        "comma_p": logp[::4, 9, comma].exp().tolist(),
        "prefix": bool((greedy[0, :2] == pairs[0, 1:3]).all()),
    }


@torch.inference_mode()
def diagnose(adapter, example, tokenizer, device, bf16, verify):
    prefix, pairs, pos = encode_probe(example, tokenizer)
    prompt = torch.tensor([prefix], device=device)
    pairs = torch.tensor(pairs, device=device)
    pos = torch.tensor(pos, device=device)
    if len(
        prefix
    ) < adapter.model.config.window_size + adapter.model.config.top_k or pos.max() >= len(prefix):
        raise ValueError("Need a sparse prefix containing all evidence")
    result = {"positions": pos[:, 0].tolist(), "inputs": example.inputs}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        cache = expand_cache(adapter.prefill(prompt), len(pairs))
        for mode in MODES:
            probe = Probe(pos, mode, verify)
            with probe.install(adapter.model):
                logits = adapter.model(pairs, cache=cache).logits
            if mode == "clean":
                if verify:
                    native = adapter.model(pairs, cache=cache).logits
                    if not torch.equal(native, logits):
                        raise RuntimeError("Clean probe changed logits")
                result.update(probe.traces())
            result[mode] = scores(logits, pairs)
    return result
