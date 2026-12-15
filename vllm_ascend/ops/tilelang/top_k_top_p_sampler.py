# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Optional TileLang top-k/top-p filtering and its per-device JIT lifecycle."""

from dataclasses import dataclass
from itertools import product

import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

_SUPPORTED_DTYPES = {torch.float32: "float32", torch.bfloat16: "bfloat16"}
_VOCAB_ALIGNMENT = 64
_USE_TILELANG_TOP_K_TOP_P = HAS_TILELANG and get_current_hardware_profile().supports(
    HardwareCapability.TILELANG_TOP_K_TOP_P
)


@dataclass(frozen=True)
class TopKTopPCompileKey:
    vocab_size: int
    logits_dtype: str
    has_top_p: bool
    has_top_k: bool


class TopKTopPKernel(AscendTileLangJitKernel[TopKTopPCompileKey]):
    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        with torch.npu.device(device):
            # Optional inputs keep a stable descriptor when their variant does not read them.
            self.disabled_top_p = torch.empty(1, dtype=torch.float32, device=device)
            self.disabled_top_k = torch.empty(1, dtype=torch.int32, device=device)

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key: TopKTopPCompileKey):
        # The lazy TileLang factory specializes solely on the compile key.
        return {}

    def compile(self, compile_key: TopKTopPCompileKey) -> None:
        if compile_key in self._compiled_cache:
            return
        with torch.npu.device(self.device):
            self._check_device()
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("TileLang specialization was not warmed before ACL Graph capture.")
            # Calling the factory already returns a launchable JITKernel.
            self._compiled_cache[compile_key] = self.kernel(compile_key)

    def __call__(self, logits, top_p, top_k, output):
        self._check_device()
        key = TopKTopPCompileKey(
            logits.shape[1],
            _SUPPORTED_DTYPES[logits.dtype],
            top_p is not None,
            top_k is not None,
        )
        executor = self._get_or_compile(key)
        rows = logits.shape[0]
        executor(
            logits,
            top_p if top_p is not None else self.disabled_top_p.repeat(rows),
            top_k if top_k is not None else self.disabled_top_k.repeat(rows),
            output,
        )

    def kernel(self, key: TopKTopPCompileKey):
        from vllm_ascend.ops.tilelang.top_k_top_p import top_k_top_p_tl

        return top_k_top_p_tl(
            vocab_size=key.vocab_size,
            logits_dtype=key.logits_dtype,
            has_top_p=key.has_top_p,
            has_top_k=key.has_top_k,
        )


class TopKTopPOwner:
    def __init__(self, device: torch.device):
        self.device = device
        self.kernel = TopKTopPKernel(device)

    def register_warmup(self, vocab_size: int, logits_dtype: torch.dtype) -> None:
        if vocab_size < _VOCAB_ALIGNMENT or vocab_size % _VOCAB_ALIGNMENT or logits_dtype not in _SUPPORTED_DTYPES:
            return
        dtype_name = _SUPPORTED_DTYPES[logits_dtype]
        self.kernel.register_warmup(
            [
                TopKTopPCompileKey(vocab_size, dtype_name, has_top_p, has_top_k)
                for has_top_p, has_top_k in product((False, True), repeat=2)
                if has_top_p or has_top_k
            ]
        )


# Model loading installs one owner per worker device before warmup/capture; sampling only borrows it.
_OWNERS: dict[int, TopKTopPOwner] = {}


def configure_top_k_top_p(
    device: torch.device,
    vocab_size: int,
    logits_dtype: torch.dtype,
    jit_warmup_registry: JitWarmupRegistry | None,
) -> None:
    if not _USE_TILELANG_TOP_K_TOP_P:
        return
    owner = TopKTopPOwner(device)
    _OWNERS[device.index] = owner
    if jit_warmup_registry is not None:
        with jit_warmup_registry.activate():
            owner.register_warmup(vocab_size, logits_dtype)


def _valid_optional_tensor(value: torch.Tensor | None, rows: int, device: torch.device, dtype: torch.dtype) -> bool:
    return value is None or (
        value.device == device
        and value.dtype == dtype
        and value.ndim == 1
        and value.shape[0] == rows
        and value.stride(0) >= 1
    )


def try_apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
) -> torch.Tensor | None:
    if (
        logits.ndim != 2
        or logits.dtype not in _SUPPORTED_DTYPES
        or logits.shape[1] < _VOCAB_ALIGNMENT
        or logits.shape[1] % _VOCAB_ALIGNMENT
        or logits.stride(1) != 1
        or logits.stride(0) < logits.shape[1]
        or not _valid_optional_tensor(top_p, logits.shape[0], logits.device, torch.float32)
        or not _valid_optional_tensor(top_k, logits.shape[0], logits.device, torch.int32)
    ):
        return None
    owner = _OWNERS.get(logits.device.index)
    if owner is None:
        return None
    if top_k is None and top_p is None:
        return logits.float()
    output = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
    owner.kernel(logits, top_p, top_k, output)
    return output
