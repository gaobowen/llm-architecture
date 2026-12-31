"""Generation, per-example scoring, data-parallel coverage and restart checks."""

import json
from dataclasses import asdict, replace

import pytest

torch = pytest.importorskip("torch")

from evaluation import ruler
from evaluation.adapters.hysparse2 import HySparse2Adapter
from evaluation.generation import generate
from HySparse2 import HySparse2Config, HySparse2ForCausalLM
from scripts import analyze_ruler, evaluate_ruler, prepare_data


class Increment:
    def prefill(self, inputs):
        return inputs.size(1)

    def decode(self, inputs, cache):
        targets = (inputs[:, -1] + 1) % 10
        return torch.nn.functional.one_hot(targets, 10).float(), (cache or 0) + 1


def test_variable_length_and_stop():
    result = generate(
        Increment(),
        [[8], [0, 2, 4], [2, 3, 1, 0, 0, 0, 0]],
        4,
        torch.device("cpu"),
        eos=0,
        stops=[[6, 7]],
    )
    assert [(r.tokens, r.finish_reason) for r in result] == [
        ([9], "eos"),
        ([5], "stop"),
        ([1, 2, 3, 4], "length"),
    ]
    with pytest.raises(ValueError):
        generate(Increment(), [[]], 2, torch.device("cpu"), eos=0)


@pytest.fixture
def tiny(tmp_path):
    cfg = replace(
        HySparse2Config.tiny(vocab_size=64),
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        head_dim=16,
        sparse_layers_per_block=1,
        window_size=3,
        top_k=4,
    )
    torch.manual_seed(11)
    model = HySparse2ForCausalLM(cfg)
    path = tmp_path / "model.pt"
    config = {
        "model": asdict(cfg),
        "layout": {"seq_len": 32, "batch_size": 1, "world_size": 1},
        "manifest_sha256": "test",
        "eval_batches": 1,
    }
    torch.save({"model": model.state_dict(), "config": config, "step": 321}, path)
    return path


def test_cache_matches_repeated_full_forward(tiny):
    device = torch.device("cpu")
    adapter = HySparse2Adapter(tiny, device)
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11, 12, 13]]
    result = generate(adapter, prompts, 5, device, eos=0)
    with torch.inference_mode():
        for p, c in zip(prompts, result, strict=True):
            ids = p.copy()
            for _ in range(5):
                token = int(adapter(torch.tensor([ids]))[0, -1].argmax())
                if token == 0:
                    break
                ids.append(token)
            assert c.tokens == ids[len(p) :]


def test_scoring_and_batches():
    assert ruler.match("qa_2", "   x FOOTBALL! ", ["other", "ball"]) == 1.0
    assert ruler.match("niah_multiquery", "ABC\x01def", ["abc", "abc def", "def", "ghi"]) == 0.5
    assert ruler.match("cwe", "", ["word"]) == 0
    rows = [ruler.Example("vt", i, "", length, ["x"]) for i, length in enumerate((7, 3, 4, 4, 20))]
    rows.append(ruler.Example("qa_1", 5, "", 7, ["y"]))
    groups = list(ruler.batches(rows, 2, 2))
    assert [[r.index for r in b] for b in groups] == [[1, 2], [3], [0], [4], [5]]


def test_retrieval_distance_boundary_and_partial_hits():
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"1234567": 0, "x": 1}))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    examples = [
        ruler.Example("niah_single_1", i, prompt, 3, ["1234567"])
        for i, prompt in enumerate(("1234567 x x", "x 1234567 x", "1234567 1234567 x"))
    ]
    examples.append(ruler.Example("niah_multiquery", 0, "x", 1, ["foo", "bar"]))
    rows = [{"prediction": "9999999 1234567", "score": 1.0}] * 3
    rows.append({"prediction": "Foo foo", "score": 0.5})
    stats = analyze_ruler.retrieval(rows, examples, tokenizer, distance=2)
    assert stats["distant"]["niah_single_1"] == {
        "eligible": 1,
        "hits": 1,
        "first_number_hits": 0,
        "ambiguous": 1,
    }
    assert stats["multi_target_hit_histograms"]["niah_multiquery"] == {1: 1}


def test_resume_and_reference_is_scorer_only(tmp_path, tiny, monkeypatch):
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            assert text == "question prefix" and not add_special_tokens
            return type("Encoding", (), {"ids": [1, 2, 3, 4]})

        def decode(self, ids, skip_special_tokens):
            return "ONE"

    monkeypatch.setattr(evaluate_ruler, "load_tokenizer", lambda _: Tokenizer())
    monkeypatch.setattr(analyze_ruler, "load_tokenizer", lambda _: Tokenizer())
    monkeypatch.setattr(ruler, "BUDGETS", {"qa_1": 2, "vt": 2})
    data = tmp_path / "data"
    data.mkdir()
    manifest = {
        "version": 1,
        "upstream": "test",
        "protocol": "base",
        "seed": 4,
        "samples": 2,
        "lengths": [32],
        "tokenizer_sha256": prepare_data.TOKENIZER_SHA256,
        "tasks": list(ruler.BUDGETS),
        "files": {},
    }
    for task in ruler.BUDGETS:
        path = data / "32" / task / "test.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(
            "".join(
                json.dumps(
                    {
                        "input": "question",
                        "answer_prefix": " prefix",
                        "outputs": ["one", "two"],
                        "length": 6,
                        "index": i,
                    }
                )
                + "\n"
                for i in range(2)
            )
        )
        manifest["files"][f"32/{task}"] = {
            "sha256": prepare_data.sha256(path),
            "count": 2,
            "max_new_tokens": 2,
        }
    (data / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "out"
    args = [
        "--device",
        "cpu",
        "--checkpoint",
        str(tiny),
        "--data-dir",
        str(data),
        "--output-dir",
        str(out),
        "--batch-size",
        "3",
    ]
    evaluate_ruler.main(args)
    summary = json.loads((out / "results.json").read_text())["results"][0]
    assert summary["score"] == 75 and summary["examples"] == 4
    (out / "32" / "part-00001.jsonl").unlink()
    evaluate_ruler.main([*args, "--resume"])
    resumed = json.loads((out / "results.json").read_text())["results"][0]
    assert resumed["ranks"][0]["reused"] == 3
    assert resumed["predictions_sha256"] == summary["predictions_sha256"]
    assert analyze_ruler.analyze(data, out)["results"][0]["distant"] == {}
    predictions = out / "32" / "predictions.jsonl"
    predictions.write_text("tamper")
    with pytest.raises(ValueError, match="Prediction checksum"):
        analyze_ruler.analyze(data, out)
    with pytest.raises(ValueError, match="Resume"):
        evaluate_ruler.main([*args, "--resume", "--batch-size", "1"])
    subset = tmp_path / "subset"
    select = [*args, "--output-dir", str(subset), "--tasks", "vt"]
    evaluate_ruler.main(select)
    result = json.loads((subset / "results.json").read_text())
    assert result["config"]["budgets"] == {"vt": 2}
    assert result["results"][0]["by_task"] == {"vt": 50.0}
    assert result["results"][0]["examples"] == 2
    assert analyze_ruler.analyze(data, subset)["results"][0]["length"] == 32
    with pytest.raises(ValueError, match="Resume"):
        evaluate_ruler.main([*select, "--resume", "--tasks", "qa_1"])
    with pytest.raises(SystemExit):
        evaluate_ruler.parse_args([*args, "--tasks", "vt", "vt"])
    path.write_text("tamper")
    with pytest.raises(ValueError, match="checksum"):
        ruler.load_examples(data, manifest, 32)
