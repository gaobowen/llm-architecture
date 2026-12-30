"""Check fused ports on the supported CUDA geometry, including actual graph replay."""

import importlib
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from HySparse2.decode import StaticDecoder
from scripts.architectures import ARCHITECTURES

Config, Model = ARCHITECTURES["hysparse2-loom"]
gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="SM80+ CUDA"
)


def test_unsupported_and_training_paths():
    model = Model(Config.tiny(vocab_size=59))
    model.model.triton_ports = True
    inputs = torch.randint(0, 59, (2, 3))
    model(inputs).logits.sum().backward()
    assert model.model.embed_write.gate.weight.grad is not None
    with pytest.raises(ValueError, match="Triton Loom requires"):
        model.eval().prefill(inputs)


@gpu
@pytest.mark.parametrize("length", [1, 37])
@torch.inference_mode()
def test_ports(length):
    ports = importlib.import_module("HySparse2-Loom.ports")
    fused = importlib.import_module("HySparse2-Loom.triton_ports")
    cfg = Config()
    torch.manual_seed(551)
    x = torch.randn(3, length, 1024, device="cuda")
    memory = torch.randn(3, length, 16, 128, device="cuda", dtype=torch.bfloat16)
    content = torch.randn(3, length, 8, 128, device="cuda", dtype=torch.bfloat16)

    def check(a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        op = ports.Shift(cfg).cuda()
        for prev in (None, torch.randn_like(memory[:, :1])):
            check(fused.shift(op, x, memory, prev), op(x, memory, prev))
        for query, kv in ((True, True), (True, False), (False, True)):
            op = ports.Read(cfg, query=query, kv=kv).cuda()
            op.static.normal_()
            op.vo_scale.fill_(0.247813)
            op.qk_scale.fill_(1.201693)
            check(fused.read(op, x, memory), op(x, memory))
        for norm in (True, False):
            op = ports.Write(cfg, normalize_address_input=norm).cuda()
            written = op(x, content)
            check(fused.write(op, x, content), written)
            attn = torch.randn_like(memory)
            check(fused.write(op, x, content, memory, attn), memory + (attn + written))
        gate = torch.randn_like(content)
        residual = torch.randn_like(content)
        check(fused.bypass(content, gate, residual), content * gate.sigmoid() + residual)


@gpu
@torch.inference_mode()
def test_loom_graph():
    torch.manual_seed(123)
    model = (
        Model(
            replace(
                Config(),
                vocab_size=87,
                self_window_layers=1,
                num_cross_blocks=1,
                sparse_layers_per_block=1,
                window_size=8,
                top_k=16,
                query_chunk_size=8,
            )
        )
        .eval()
        .cuda()
    )
    x = torch.randint(0, 87, (2, 56), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prefix = model.prefill(x[:, :32])
        eager = StaticDecoder(model, prefix, 56, cuda_graph=False)
        model.model.triton_ports = True
        part = model.prefill(x[:, :17])
        cache = model.prefill(x[:, 17:32], part)
        model.model.triton_ports = False
        original = model.prefill(x[:, 17:32], model.prefill(x[:, :17]))
        for key in vars(original):
            torch.testing.assert_close(getattr(cache, key), getattr(original, key), rtol=0, atol=0)
        model.model.triton_ports = True
        graph = StaticDecoder(model, model.prefill(x[:, :32]), 56)
        for i in range(32, 56):
            model.model.triton_ports = False
            logits = eager.decode(x[:, i : i + 1])
            torch.testing.assert_close(graph.decode(x[:, i : i + 1]), logits, rtol=0, atol=0)
