import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from evaluation import key_binding as kb
from evaluation.adapters import ADAPTERS
from evaluation.binding_decode import ranked_numbers, search_cost
from HySparse2 import HySparse2Cache
from scripts.architectures import ARCHITECTURES


@pytest.mark.parametrize("task", kb.TASKS)
def test_queries_match_distinct_groups(task):
    keys = [f"blue-{i}" for i in range(16)]
    for n in kb.COUNTS:
        facts, queries, (a, b) = kb.assignments(task, n, keys, random.Random(23))
        assert len(facts) == 16 and len(a) == len(b) == n
        assert set(a).isdisjoint(b)
        for q, indices in zip(queries, (a, b), strict=True):
            assert set(q) == {facts[i] for i in indices}
            assert len(q) == (1 if task == kb.TASKS[0] else n)
            assert all((k in q) == (i in indices) for i, k in enumerate(facts))


def test_numbers_are_standalone():
    seq = kb.extract("1234567, 1234567, 2234567 12345678 0012345")
    assert seq == ["1234567", "1234567", "2234567", "0012345"]
    assert kb.classify(SimpleNamespace(numbers=["2234567", "1234567"]), seq) == [1, 1, 0, -1]


class Chars:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text.encode()))


class Toy:
    def __init__(self):
        self.rows = 0

    def prefill(self, x):
        return HySparse2Cache((), ((x[:, :1], x[:, :1]),))

    def decode(self, x, cache):
        self.rows += len(x)
        identity = cache.cross_kv[0][0]
        logits = torch.zeros(len(x), 128)
        logits.scatter_(1, identity, 12.0)
        return logits, cache


def test_count_blind_ranking_budget_and_cache_isolation():
    adapter = Toy()
    result = ranked_numbers(adapter, Chars(), [[49, 32], [50, 32]], torch.device("cpu"), False)
    assert result[0][0] == "1111111" and result[1][0] == "2222222"
    assert all(len(row) == len(set(row)) == 6 for row in result)
    assert adapter.rows == 2 * search_cost() == 252
    assert search_cost() <= kb.BUDGET


@pytest.mark.parametrize("name", ["hysparse2", "hysparse2-loom"])
def test_ranked_decode_real_cache(name):
    cfg, cls = ARCHITECTURES[name]
    torch.manual_seed(42)
    adapter = ADAPTERS[name].__new__(ADAPTERS[name])
    adapter.model = cls(cfg.tiny(vocab_size=128)).eval()
    prompts = [[97] * 55, [98] * 55]
    rows = ranked_numbers(adapter, Chars(), prompts, torch.device("cpu"), False, slots=2)
    assert len(rows) == 2 and all(len(set(row)) == 2 for row in rows)
    assert (
        rows[0]
        == ranked_numbers(adapter, Chars(), prompts[:1], torch.device("cpu"), False, slots=2)[0]
    )


def test_query_independent_copy_cancels_and_wrong_numbers_count():
    from scripts.analyze_key_binding import score

    left = {"wanted": [0, 1], "alternate": [2, 3], "free": {"values": [1, 1, 5, -1], "distinct": 3}}
    right = {**left, "wanted": left["alternate"], "alternate": left["wanted"]}
    a, b = score(left, "free"), score(right, "free")
    assert a["swap_gap"] == -b["swap_gap"] == 0.5
    assert a["prefix_gap"] == -b["prefix_gap"]
    assert a["first"] and b["first_wrong"]
    assert a["f1"] == 0.4 and a["precision"] == pytest.approx(1 / 3)
    assert a["incorrect_key"] == a["absent"] == 1
    assert a["repeated"] and not a["exact"]
    assert a["later_contribution"] == 0 and a["later_hit"] == 0


def test_rank_cutoff_used_only_by_scoring():
    from scripts.analyze_key_binding import score

    row = {
        "wanted": [3, 4],
        "alternate": [7, 8],
        "ranked": {"values": [3, 4, 7, -1, 10, 12], "distinct": 6},
    }
    r = score(row, "ranked")
    assert r["prefix_exact"] and not r["exact"] and r["complete"]
    assert r["prefix_gap"] == 1 and r["swap_gap"] == 0.5
    assert r["first_contribution"] + r["later_contribution"] == r["prefix_recall"]
    row["wanted"] = [3, 4, 12]
    r = score(row, "ranked")
    assert r["prefix_recall"] == pytest.approx(2 / 3)
    assert r["prefix_wrong"] == pytest.approx(1 / 3) and r["recall"] == 1


def test_bootstrap_clusters_both_questions():
    import numpy as np

    from scripts.analyze_key_binding import INTERVALS, bootstrap, contrast

    docs = [("a", 2, i) for i in range(3)] + [("b", 4, i) for i in range(3)]
    w = bootstrap(docs)
    assert np.allclose(w[:, :3].sum(1), 0.5)
    a = {k: np.tile([1.0, 0.0], 6) for k in INTERVALS}
    b = {k: 1 - x for k, x in a.items()}
    assert contrast(a, b, w)["first"]["ci95_pp"] == [0.0, 0.0]


@pytest.mark.parametrize("arch", ["qwen3.8-mhc", "qwen3.8-integral-mhc", "qwen3.8-kda-mhc"])
def test_probe_branched_scores_match_full_forward(arch):
    from scripts.probe_key_binding import candidate_scores

    torch.manual_seed(130)
    config, constructor = ARCHITECTURES[arch]
    model = constructor(config.tiny(vocab_size=43)).eval()
    prompts = torch.randint(43, (2, 19))
    options = torch.randint(43, (2, 4, 8))
    with torch.inference_mode():
        scores = candidate_scores(model, prompts, options, False)
        x = torch.cat((prompts.repeat_interleave(4, 0), options.flatten(0, 1)), dim=1)
        logits = model(x[:, :-1]).logits[:, -7:]
        ref = logits.log_softmax(-1).gather(-1, x[:, -7:, None]).sum(1).reshape_as(scores)
        torch.testing.assert_close(scores, ref, atol=1e-5, rtol=1e-5)


def test_paired_probe_cancels_value_preferences():
    from scripts.probe_key_binding import summarize

    task = kb.TASKS[1]
    rows = [
        {
            "task": task,
            "pair": 0,
            "side": side,
            "wanted": wanted,
            "alternate": alternate,
            "logprobs": [-1.0, -1.0, -3.0, -3.0] + [-4.0] * 12,
        }
        for side, (wanted, alternate) in enumerate([([0, 1], [2, 3]), ([2, 3], [0, 1])])
    ]
    neutral = summarize(rows)[task]
    assert neutral["pair_accuracy"] == 0.5
    assert neutral["recall_at_n"] == neutral["alternate_recall_at_n"] == 0.5
    rows[1]["logprobs"][:4] = [-4.0, -4.0, -3.0, -3.0]
    matched = summarize(rows)[task]
    assert matched["pair_accuracy"] == matched["recall_at_n"] == 1
    assert matched["alternate_recall_at_n"] == 0
    assert matched["chance_recall"] == 0.125
    rows[0]["alternate"] = [8, 9]
    with pytest.raises(ValueError, match="swap"):
        summarize(rows)
