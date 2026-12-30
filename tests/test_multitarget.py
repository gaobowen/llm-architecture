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
