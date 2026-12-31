"""Check real cursor movement, masking, ring wrap, resets and Loom state on both backbones."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from HySparse2.decode import StaticDecoder
from scripts.architectures import HYSPARSE_ARCHITECTURES


def small(name, top_k=5):
    config, model = HYSPARSE_ARCHITECTURES[name]
    cfg = replace(
        config.tiny(vocab_size=59),
        window_size=4,
        top_k=top_k,
        query_chunk_size=6,
        key_chunk_size=8,
        self_window_layers=2,
    )
    return model(cfg).eval()


@pytest.mark.parametrize("name", HYSPARSE_ARCHITECTURES)
@pytest.mark.parametrize("top_k", [0, 5])
@torch.inference_mode()
def test_static_decode(name, top_k):
    torch.manual_seed(40)
    model = small(name, top_k)
    tokens = torch.randint(0, 59, (2, 29))
    decoder = StaticDecoder(model, model.prefill(tokens[:, :14]), 29, cuda_graph=False)
    addresses = [kv[0].data_ptr() for kv in (*decoder.self_kv, *decoder.cross_kv)]
    for n in [14, 2, 25]:
        prefix = model.prefill(tokens[:, :n])
        decoder.reset(prefix)
        for i in range(n, 29):
            x = tokens[:, i : i + 1]
            result = model(x, cache=prefix, use_cache=True)
            logits = decoder.decode(x)
            torch.testing.assert_close(logits, result.logits[:, -1], atol=2e-5, rtol=2e-5)
            prefix = result.cache
            assert decoder.length.item() == i + 1
        with pytest.raises(ValueError, match="exhausted"):
            decoder.decode(x)
    assert addresses == [kv[0].data_ptr() for kv in (*decoder.self_kv, *decoder.cross_kv)]
    with pytest.raises(ValueError):
        decoder.reset(model.prefill(tokens[:1, :2]))


@torch.inference_mode()
def test_trimmed_prefill_preserves_cache_and_skips_last_output(monkeypatch):
    import HySparse2.model as impl

    torch.manual_seed(55)
    model = small("hysparse2")
    x = torch.randint(0, 59, (2, 55))
    previous = model.prefill(x[:, :6])
    expected = model.model._self_decode(x[:, 6:], previous, True)[1:]
    calls = []
    for op in ("full_attention", "selected_attention"):
        fn = getattr(impl, op)

        def record(q, *args, original=fn):
            calls.append(q.size(1))
            return original(q, *args)

        monkeypatch.setattr(impl, op, record)
    cache = model.prefill(x[:, 6:], previous)
    assert calls == [49, 49, 7, 7]
    torch.testing.assert_close((cache.self_kv, cache.cross_kv), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test")
@pytest.mark.parametrize("name", HYSPARSE_ARCHITECTURES)
@torch.inference_mode()
def test_graph_reuse(name):
    torch.manual_seed(13)
    model = small(name).cuda()
    x = torch.randint(0, 59, (2, 27), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prefix = model.prefill(x[:, :10])
        dynamic = StaticDecoder(model, prefix, 27, cuda_graph=False)
        graph = StaticDecoder(model, prefix, 27)
        for n in (10, 2, 19):
            prefix = model.prefill(x[:, :n])
            dynamic.reset(prefix)
            graph.reset(prefix)
            for i in range(n, 27):
                token = x[:, i : i + 1]
                torch.testing.assert_close(
                    graph.decode(token), dynamic.decode(token), rtol=0, atol=0
                )


def test_rank_and_microbatch_aggregation():
    from scripts.benchmark_decode import prefill, summarize

    model = small("hysparse2-loom")
    prompts = torch.randint(0, 59, (5, 13))
    prefix = prefill(model, prompts, 2)
    assert prefix.previous[0].size(0) == 5 and prefix.length == 12
    expected = model.prefill(prompts[:, :-1])
    torch.testing.assert_close(prefix.cross_kv, expected.cross_kv)
    torch.testing.assert_close(prefix.previous, expected.previous)

    def rank(values):
        rows = [{"prefill_ms": x, "tpot_ms": x / 10, "first_bytes": x * 7} for x in values]
        return {
            "eager": rows,
            "graph": rows,
            "check": {"changed_top1": 1},
            "setup_ms": 1,
            "setup_bytes": 2,
            "static_bytes": 3,
        }

    agg = summarize([rank([50, 1, 7]), rank([10, 12, 1])], 2, 13)
    assert agg["graph"]["prefill_tps"] == 4000
    assert agg["graph"]["decode_tps"] == pytest.approx(4000 / 1.2)
    assert agg["graph"]["first_bytes"] == 350
    assert agg["check"]["changed_top1"] == 2
