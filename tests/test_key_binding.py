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
