from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from evaluation.multitarget import diagnose, force_positions, generation, scores, sparse_read
from evaluation.ruler import Example
from scripts.architectures import ARCHITECTURES

REFS = ["1234567", "1240001", "2345000", "3456000"]


class Chars:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text.encode()), char_to_token=lambda i: i)


def test_greedy_trace():
    r = generation(": 1234567, 1234567. 11240001", REFS)
    assert r["hits"] == 2 and r["distinct"] == 1 and r["repeat_only"] and r["comma"]
    assert r["first"] == 0 and not r["period"]
    assert generation("  3456000. 2345000", REFS)["distinct"] == 2
    p = torch.randint(10, (16, 19))
    logits = torch.nn.functional.one_hot(p.roll(-1, 1), 10).float()
    logits[5, 11].zero_()
    logits[5, 11, (p[5, 12] + 1) % 10] = 1
    result = scores(logits, p)
    assert all(result["first_hit"])
    assert result["second_hit"][1] == [True, False, True, True]


def test_force_positions_preserves_local_and_priority():
    ids = torch.tensor([[[18, 17, 9, 6, 8, 7, 5, 4, 3, 2, 1]]])
    out = force_positions(ids, torch.tensor([18, 9, 10, 11]), 2)
    assert out[0, 0, :9].tolist() == ids[0, 0, :9].tolist()
    assert set(out[0, 0, -2:].tolist()) == {10, 11}
    assert torch.equal(force_positions(out, torch.tensor([9, 10, 11]), 2), out)


def test_sparse_intervention_includes_sink():
    q = torch.zeros(1, 1, 1, 2)
    k = torch.zeros(1, 2, 2)
    v = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    for mode, expected in [("clean", 1 / 3), ("remove", 0), ("boost", 4 / 6)]:
        result, w = sparse_read(
            q, k, v, torch.tensor([[[0, 1]]]), torch.zeros(1), torch.tensor([[[True, False]]]), mode
        )
        assert w[0, 0, 0, 0].item() == pytest.approx(expected)
        assert result[0, 0, 0, 0].item() == pytest.approx(expected)


@pytest.mark.parametrize("name", ["hysparse2", "hysparse2-loom"])
def test_probe(name):
    cfg, cls = ARCHITECTURES[name]
    m = cls(replace(cfg.tiny(vocab_size=128), top_k=64)).eval()
    adapter = SimpleNamespace(model=m, prefill=m.prefill)
    prompt = " ".join(REFS) + "!" * 68
    ex = Example("niah_multivalue", 0, prompt, len(prompt), REFS)
    r = diagnose(adapter, ex, Chars(), torch.device("cpu"), False, True)
    assert torch.tensor(r["coverage"]).shape == (2, 5, 4, 7)
    assert torch.tensor(r["sparse"]).shape == (4, 5, 4)
    assert torch.tensor(r["anchor"]).shape == (2, 5, 4)
    assert torch.tensor(r["digit"]).shape == (16, 2)
    assert torch.isfinite(torch.tensor(r["boost"]["second_lp"])).all()
    with pytest.raises(ValueError, match="Nonunique"):
        diagnose(
            adapter,
            replace(ex, prompt=prompt + REFS[0], inputs=len(prompt) + 7),
            Chars(),
            torch.device("cpu"),
            False,
            True,
        )


@pytest.mark.parametrize("name", ["hysparse2", "hysparse2-loom"])
def test_lists(name):
    from evaluation.adapters import ADAPTERS
    from evaluation.number_lists import generate_lists, score_lists

    cfg, cls = ARCHITECTURES[name]
    adapter = ADAPTERS[name].__new__(ADAPTERS[name])
    adapter.model = cls(cfg.tiny(vocab_size=128)).eval()
    outputs = generate_lists(adapter, Chars(), "?" * 75, torch.device("cpu"), False)
    assert outputs["beam"][0] == outputs["unique"][0]
    assert all(len(num) == 7 for nums in outputs.values() for num in nums)
    assert len(set(outputs["unique"])) == 4
    assert score_lists(outputs, outputs["unique"])["unique"]["hits"] == 4


def test_beam_search_and_uniqueness():
    from evaluation.number_lists import generate_lists
    from HySparse2.model import HySparse2Cache

    class Toy:
        def prefill(self, x):
            return HySparse2Cache((), ())

        def decode(self, x, cache):
            logits = torch.full((len(x), 128), -100.0)
            logits[:, 48:58] = 0
            # Top digit '1' has an uncertain continuation. Lower-ranked '2' is stable.
            logits[x[:, -1] == 32, 49] = 2
            logits[x[:, -1] == 32, 50] = 1.9
            logits[x[:, -1] == 50, 50] = 10
            return logits, cache

    r = generate_lists(Toy(), Chars(), "???", torch.device("cpu"), False)
    assert r["greedy"][0].startswith("1")
    assert r["beam"] == ["2222222"] * 4
    assert r["unique"][0] == "2222222" and len(set(r["unique"])) == 4


def test_separator_preserves_prompt_and_other_tokens():
    from evaluation.separator import Separator

    batch = [Example("niah_multiquery", i, "X" * n, n, REFS) for i, n in enumerate([2, 5, 4])]
    streams = [": 1234567. ABCDE", "xxx: 2345000. BC", "xx: abcdefg. 234"]

    class Fixed:
        def decode(self, ids, cache):
            tok = torch.tensor([ord(s[cache]) for s in streams])
            return torch.nn.functional.one_hot(tok, 128).float(), cache + 1

    wrapper = Separator(Fixed(), batch, Chars(), torch.device("cpu"))
    out = ["", "", ""]
    for i in range(15):
        logits, _ = wrapper.decode(None, i)
        for j, token in enumerate(logits.argmax(-1)):
            out[j] += chr(token)
    assert out == [
        streams[0][:15].replace(". ", ", "),
        streams[1][:15].replace(". ", ", "),
        streams[2][:15],
    ]
    assert wrapper.changed.tolist() == [True, True, False]


def test_distant_coverage_masks_local_and_previous():
    import numpy as np

    from scripts.analyze_multitarget import probe_metrics

    # One near value, three distant. Each distant value can be new on three rows.
    cover = np.ones((2, 5, 4, 7), int)
    cover[:, 1, 0, 0] = 0  # already supplied
    cover[:, 2, 0, 0] = 0  # missing in both
    cover[0, 2, 1, 1] = 0
    cover[:, :, 3, :] = 0  # local
    row = {
        "inputs": 2048,
        "positions": [10, 20, 30, 2000],
        "coverage": cover,
        "anchor": np.zeros((2, 5, 4)),
        "sparse": np.zeros((10, 5, 4)),
        "digit": np.zeros((16, 2)),
    }
    for mode in ("clean", "include", "remove", "boost"):
        row[mode] = {
            "first_hit": [1, 0, 0, 0],
            "second_hit": np.eye(4, dtype=bool),
            "second_lp": np.eye(4),
            "comma": [True] * 4,
        }
    x = probe_metrics(row)
    assert x["distant_groups"] == 9 and x["full_new_count"] == 8
    assert x["clean_repeat"] == 1 and x["clean_new"] == 0


def test_paired_interval_preserves_question_pairing():
    from collections import defaultdict

    import numpy as np

    from scripts.analyze_multitarget import intervals

    original = np.linspace(0, 0.5, 200)
    base = defaultdict(lambda: original)
    candidate = defaultdict(lambda: original)
    candidate["separator_score"] = original + 0.25
    result = intervals([base, candidate])
    assert result["separator_gain_loom_minus_base_score"]["ci95_pp"] == [25, 25]
    assert result["loom_minus_base_free_two"]["ci95_pp"] == [0, 0]
