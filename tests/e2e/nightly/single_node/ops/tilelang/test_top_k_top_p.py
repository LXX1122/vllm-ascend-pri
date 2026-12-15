# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.top_k_top_p_sampler import TopKTopPKernel, configure_top_k_top_p, try_apply_top_k_top_p

pytestmark = pytest.mark.skipif(not is_950() or not HAS_TILELANG, reason="TileLang requires Ascend 950")


def _reference(logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None) -> torch.Tensor:
    # The TileLang kernel converts BF16 logits to FP32 before filtering.
    logits_cpu = logits.cpu().float()
    return apply_top_k_top_p_pytorch(
        logits_cpu.clone(),
        k.cpu() if k is not None else None,
        p.cpu() if p is not None else None,
    )


def _assert_matches(logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None) -> None:
    expected = _reference(logits, k, p)
    actual = try_apply_top_k_top_p(logits, k, p)
    assert actual is not None, "the TileLang path must not fall back for these inputs"
    actual = actual.cpu()
    # The op only masks/copies logits, so equal retain sets must be bit-exact.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_top_k_top_p_rejects_cold_capture(monkeypatch):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    configure_top_k_top_p(device, 64, torch.float32, None)
    logits = torch.arange(64, dtype=torch.float32, device=device).unsqueeze(0)
    k = torch.tensor([4], dtype=torch.int32, device=device)
    with monkeypatch.context() as capture:
        capture.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="not warmed"):
            try_apply_top_k_top_p(logits, k, None)
    _assert_matches(logits, k, None)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_top_k_top_p_warmup_reuses_executors(dtype, monkeypatch):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    registry = JitWarmupRegistry(None)
    configure_top_k_top_p(device, 64, dtype, registry)
    registry.warmup()

    def unexpected_compile(self, compile_key):
        pytest.fail(f"Unwarmed runtime specialization: {compile_key}")

    monkeypatch.setattr(TopKTopPKernel, "compile", unexpected_compile)
    for rows in (1, 3):
        logits = torch.arange(64, dtype=dtype).repeat(rows, 1).to(device)
        k = torch.full((rows,), 4, dtype=torch.int32, device=device)
        p = torch.full((rows,), 0.9, dtype=torch.float32, device=device)
        _assert_matches(logits, k, None)
        _assert_matches(logits, None, p)
        _assert_matches(logits, k, p)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vocab_size", [64, 320])
def test_top_k_top_p_accuracy(dtype, vocab_size):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    registry = JitWarmupRegistry(None)
    configure_top_k_top_p(device, vocab_size, dtype, registry)
    registry.warmup()

    rows = 8
    generator = torch.Generator().manual_seed(20261214)
    k = torch.tensor(
        [1, 2, 3, 8, vocab_size // 2, vocab_size - 1, vocab_size, vocab_size],
        dtype=torch.int32,
        device=device,
    )
    p = torch.tensor([0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 1.0], device=device)

    # Cover both small and large logit gaps, including the renormalized
    # top-k -> top-p path, rather than testing only uniform random inputs.
    for scale in (1e-3, 1.0, 20.0):
        logits_cpu = torch.randn(rows, vocab_size, generator=generator) * scale
        logits = logits_cpu.to(dtype).to(device)
        _assert_matches(logits, k, None)
        _assert_matches(logits, None, p)
        _assert_matches(logits, k, p)

    # A non-power-of-two chunk count and extreme values exercise numerical
    # limits while retaining exact PyTorch mask semantics.
    edge_cpu = torch.full((5, vocab_size), float("-inf"), dtype=torch.float32)
    ordered = torch.arange(vocab_size, dtype=torch.float32) * 0.5 - 100.0
    edge_cpu[0] = ordered
    edge_cpu[1] = ordered.flip(0)
    edge_cpu[2, :8] = torch.tensor([1000, -1000, 100, -100, 6, 5, 4, 3])
    edge_cpu[3] = torch.randn(vocab_size, generator=generator) * 1e-3
    edge_cpu[3, vocab_size // 2 :] = float("-inf")
    edge = edge_cpu.to(dtype).to(device)
    edge_k = torch.tensor([vocab_size, 8, 8, 1, vocab_size], dtype=torch.int32, device=device)
    edge_p = torch.tensor([0.9, 0.5, 0.5, 0.0, 1.0], device=device)
    _assert_matches(edge, edge_k, None)
    _assert_matches(edge, None, edge_p)
    _assert_matches(edge, edge_k, edge_p)

    # Top-k keeps all values equal to its threshold, just like PyTorch.
    tied_cpu = torch.full((2, vocab_size), -20.0, dtype=torch.float32)
    tied_cpu[0, :8] = torch.tensor([6, 5, 4, 4, 4, 3, 2, 1])
    tied_cpu[1, :8] = torch.tensor([4, 4, 4, 4, 3, 2, 1, 0])
    tied = tied_cpu.to(dtype).to(device)
    _assert_matches(tied[:1], torch.tensor([3], dtype=torch.int32, device=device), None)
    _assert_matches(
        tied[1:],
        torch.tensor([4], dtype=torch.int32, device=device),
        torch.tensor([1.0], device=device),
    )
