"""Long-gap multi-query associative recall with ground-truth evidence positions."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class MQAR:
    length: int
    pairs: int
    seed: int
    vocab_size: int
    window: int
    top_k: int
    first_token: int = 256

    def __post_init__(self):
        if self.pairs < 2 or self.seed < 0 or min(self.top_k, self.window, self.first_token) < 1:
            raise ValueError("Require at least two pairs, a nonnegative seed and positive budgets")
        if self.vocab_size - self.first_token <= self.suffix:
            raise ValueError("Need distinct key/value tokens and at least one filler token")
        first_query = self.length - self.suffix
        if first_query - (self.suffix - 1) < self.window:
            raise ValueError("All evidence must be outside the local window")
        if first_query + 1 - self.window <= self.top_k:
            raise ValueError("Every query must have more distant candidates than Top-K")

    @property
    def suffix(self):
        return 2 * self.pairs

    @property
    def queries(self):
        return np.arange(self.length - self.suffix, self.length, 2)

    def example(self, index: int):
        """Pairs, a random gap, then shuffled queries interleaved with non-answer fillers."""
        # Changing length, batch size or rank keeps pairs and query order fixed.
        rng = np.random.default_rng([self.seed, index])
        symbols = rng.permutation(np.arange(self.first_token, self.vocab_size))
        filler = symbols[self.suffix :]
        value_positions = 2 * rng.permutation(self.pairs) + 1
        inputs = np.empty(self.length, dtype=np.int64)
        inputs[: self.suffix] = symbols[: self.suffix]
        inputs[-self.suffix :: 2] = inputs[value_positions - 1]
        inputs[1 - self.suffix :: 2] = rng.choice(filler, self.pairs)
        inputs[self.suffix : -self.suffix] = rng.choice(filler, self.length - 2 * self.suffix)
        return inputs, value_positions

    def batch(self, indices, device):
        tokens, positions = zip(*(self.example(i) for i in indices), strict=True)
        return tuple(torch.as_tensor(np.stack(x), device=device) for x in (tokens, positions))

    def score(self, tokens, positions, logits, distant):
        """Count per sequence. Indices are [anchor, batch, query, selected position]."""
        batch = tokens.shape[0]
        if (
            distant.ndim != 4
            or not distant.size(0)
            or distant.shape[1:] != (batch, self.pairs, self.top_k)
            or logits.shape != (batch, self.pairs, self.vocab_size)
            or positions.shape != (batch, self.pairs)
        ):
            raise ValueError("Unexpected query, anchor or logit shape")
        limit = torch.as_tensor(self.queries - self.window, device=distant.device)
        ordered = distant.sort(dim=-1).values
        if (
            (ordered[..., 0] < 0).any()
            or (ordered[..., -1] > limit).any()
            or (ordered.diff(dim=-1) == 0).any()
        ):
            raise ValueError("Invalid, local, future or duplicate Top-K index")
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite MQAR logits")

        target = tokens.gather(1, positions)
        correct = logits.argmax(-1) == target
        choices = tokens[:, 1 : self.suffix : 2]
        restricted = logits.gather(-1, choices[:, None, :].expand(-1, self.pairs, -1))
        keys = (distant == (positions - 1).unsqueeze(-1)).any(-1)
        values = (distant == positions.unsqueeze(-1)).any(-1)
        # The other P-1 odd positions in the pair prefix are matched negative controls.
        others = ((distant < self.suffix) & (distant % 2 == 1)).sum(-1) - values.long()
        counts = {
            "correct": correct,
            "candidate_correct": restricted.argmax(-1) == positions // 2,
            "any_value": values.any(0),
            "all_value": values.all(0),
            "correct_and_hit": correct & values.any(0),
        }
        for a in range(distant.size(0)):
            counts[f"a{a + 1}_value"] = values[a]
            counts[f"a{a + 1}_key"] = keys[a]
            counts[f"a{a + 1}_pair"] = keys[a] & values[a]
            counts[f"a{a + 1}_other"] = others[a]
        totals = torch.stack([x.sum(-1) for x in counts.values()], dim=1).tolist()
        return [dict(zip(counts, row, strict=True)) for row in totals]

    def summarize(self, records, anchors):
        """Compute rates and paired uncertainty using entire sequences as sampling units."""
        n = len(records) * self.pairs

        def count(name):
            return sum(r[name] for r in records)

        per_anchor = []
        differences = []
        for a in range(1, anchors + 1):
            hits = {k: count(f"a{a}_{k}") for k in ("key", "value", "pair", "other")}
            per_anchor.append(
                {
                    "anchor": a,
                    "counts": hits,
                    "key_rate": hits["key"] / n,
                    "value_rate": hits["value"] / n,
                    "pair_rate": hits["pair"] / n,
                    "other_value_rate": hits["other"] / (n * (self.pairs - 1)),
                }
            )
            differences.append(
                [
                    (r[f"a{a}_value"] - r[f"a{a}_other"] / (self.pairs - 1)) / self.pairs
                    for r in records
                ]
            )
        delta = np.mean(differences, axis=0)
        return {
            "length": self.length,
            "sequences": len(records),
            "queries": n,
            "uniform_rate": float(np.mean(self.top_k / (self.queries + 1 - self.window))),
            "anchors": per_anchor,
            "mean_value_rate": sum(a["value_rate"] for a in per_anchor) / anchors,
            "mean_other_value_rate": sum(a["other_value_rate"] for a in per_anchor) / anchors,
            "paired_difference": float(delta.mean()),
            "paired_se": float(delta.std(ddof=1) / len(records) ** 0.5)
            if len(records) > 1
            else None,
            "any_value_rate": count("any_value") / n,
            "all_value_rate": count("all_value") / n,
            "accuracy": count("correct") / n,
            "candidate_accuracy": count("candidate_correct") / n,
            "counts": {
                k: count(k)
                for k in (
                    "any_value",
                    "all_value",
                    "correct",
                    "candidate_correct",
                    "correct_and_hit",
                )
            },
        }
