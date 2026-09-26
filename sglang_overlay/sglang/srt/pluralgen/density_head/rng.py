from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import torch
import triton
import triton.language as tl


class DrawKind(IntEnum):
    MIXTURE = 1
    CATEGORICAL = 2
    SYSTEMATIC_RESAMPLE = 3
    FINAL_REDUCER = 4


@dataclass(frozen=True)
class RNGContext:
    request_seed: int
    request_id: int
    resample_epoch: int
    token_step: int


_MASK32 = 0xFFFFFFFF
_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85


def _mulhilo32(a: int, b: int) -> tuple[int, int]:
    product = (a & _MASK32) * (b & _MASK32)
    return (product >> 32) & _MASK32, product & _MASK32


def _philox4x32(counter: tuple[int, int, int, int], key: tuple[int, int]) -> tuple[int, ...]:
    c0, c1, c2, c3 = (value & _MASK32 for value in counter)
    k0, k1 = (value & _MASK32 for value in key)
    for _ in range(10):
        hi0, lo0 = _mulhilo32(_M0, c0)
        hi1, lo1 = _mulhilo32(_M1, c2)
        c0, c1, c2, c3 = (
            (hi1 ^ c1 ^ k0) & _MASK32,
            lo1,
            (hi0 ^ c3 ^ k1) & _MASK32,
            lo0,
        )
        k0 = (k0 + _W0) & _MASK32
        k1 = (k1 + _W1) & _MASK32
    return c0, c1, c2, c3


def counter_uniform(
    context: RNGContext,
    logical_slot_id: int,
    draw_kind: DrawKind,
    draw_index: int = 0,
) -> float:
    """Return a stateless uniform in [0, 1) for a logical particle draw."""

    counter = (
        logical_slot_id,
        context.token_step,
        (context.resample_epoch << 8) ^ int(draw_kind),
        draw_index,
    )
    key = (
        context.request_seed ^ (context.request_id & _MASK32),
        (context.request_seed >> 32) ^ (context.request_id >> 32),
    )
    word = _philox4x32(counter, key)[0]
    return (word + 0.5) / 2**32


def counter_uniform_tensor(
    context: RNGContext,
    logical_slot_ids: torch.Tensor,
    draw_kind: DrawKind,
    draw_index: int = 0,
    *,
    request_ids: torch.Tensor | None = None,
    resample_epochs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized Philox draws that stay on the input tensor's device."""

    slots = logical_slot_ids.to(torch.int64)
    c0 = slots & _MASK32
    c1 = torch.full_like(c0, context.token_step & _MASK32)
    epochs = (
        torch.full_like(c0, context.resample_epoch)
        if resample_epochs is None
        else resample_epochs.to(device=c0.device, dtype=torch.int64)
    )
    if epochs.shape != c0.shape:
        raise ValueError("resample epochs must align with logical slots")
    c2 = ((epochs << 8) ^ int(draw_kind)) & _MASK32
    c3 = torch.full_like(c0, draw_index & _MASK32)
    requests = (
        torch.full_like(c0, context.request_id)
        if request_ids is None
        else request_ids.to(device=c0.device, dtype=torch.int64)
    )
    if requests.shape != c0.shape:
        raise ValueError("request ids must align with logical slots")
    k0 = (context.request_seed ^ (requests & _MASK32)) & _MASK32
    k1 = ((context.request_seed >> 32) ^ (requests >> 32)) & _MASK32
    for _ in range(10):
        hi0, lo0 = _mulhilo32_tensor(_M0, c0)
        hi1, lo1 = _mulhilo32_tensor(_M1, c2)
        c0, c1, c2, c3 = (
            (hi1 ^ c1 ^ k0) & _MASK32,
            lo1,
            (hi0 ^ c3 ^ k1) & _MASK32,
            lo0,
        )
        k0 = (k0 + _W0) & _MASK32
        k1 = (k1 + _W1) & _MASK32
    return (c0.to(torch.float64) + 0.5) * (1.0 / 2**32)


def mixture_categorical_tensor(
    context: RNGContext,
    logical_slot_ids: torch.Tensor,
    first_component_weight: float,
    component_count: int,
    *,
    request_ids: torch.Tensor | None = None,
    resample_epochs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate proposal routes and categorical thresholds in one CUDA launch."""

    if component_count not in (1, 2):
        raise ValueError("PluralGen supports one or two proposal components")
    if not logical_slot_ids.is_cuda:
        mixture = counter_uniform_tensor(
            context,
            logical_slot_ids,
            DrawKind.MIXTURE,
            request_ids=request_ids,
            resample_epochs=resample_epochs,
        )
        components = (
            (mixture > first_component_weight).to(torch.int32)
            if component_count == 2
            else torch.zeros_like(logical_slot_ids, dtype=torch.int32)
        )
        categorical = counter_uniform_tensor(
            context,
            logical_slot_ids,
            DrawKind.CATEGORICAL,
            request_ids=request_ids,
            resample_epochs=resample_epochs,
        ).float()
        return components, categorical

    count = logical_slot_ids.numel()
    components = torch.empty(count, dtype=torch.int32, device=logical_slot_ids.device)
    categorical = torch.empty(count, dtype=torch.float32, device=logical_slot_ids.device)
    mixture_word_threshold = max(
        0, min(0xFFFFFFFF, math.floor(first_component_weight * 2**32 - 0.5))
    )
    requests = (
        torch.full_like(logical_slot_ids, context.request_id)
        if request_ids is None
        else request_ids.to(device=logical_slot_ids.device, dtype=torch.int64)
    )
    epochs = (
        torch.full_like(logical_slot_ids, context.resample_epoch)
        if resample_epochs is None
        else resample_epochs.to(device=logical_slot_ids.device, dtype=torch.int64)
    )
    if requests.shape != logical_slot_ids.shape or epochs.shape != logical_slot_ids.shape:
        raise ValueError("per-slot RNG metadata has the wrong shape")
    block = 256
    _mixture_categorical_kernel[(triton.cdiv(count, block),)](
        logical_slot_ids,
        requests,
        epochs,
        components,
        categorical,
        count,
        context.token_step & _MASK32,
        context.request_seed & _MASK32,
        (context.request_seed >> 32) & _MASK32,
        MIXTURE_WORD_THRESHOLD=mixture_word_threshold,
        COMPONENTS=component_count,
        BLOCK=block,
        num_warps=4,
    )
    return components, categorical


def _mulhilo32_tensor(a: int, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Split into 16-bit limbs so all intermediate products fit signed int64.
    a0 = a & 0xFFFF
    a1 = a >> 16
    b0 = b & 0xFFFF
    b1 = b >> 16
    p0 = a0 * b0
    middle = a0 * b1 + a1 * b0
    low_acc = p0 + ((middle & 0xFFFF) << 16)
    carry = low_acc >> 32
    lo = low_acc & _MASK32
    hi = (a1 * b1 + (middle >> 16) + carry) & _MASK32
    return hi, lo


@triton.jit
def _mulhilo32_cuda(a: tl.constexpr, b):
    product = tl.full(b.shape, a, tl.uint64) * b.to(tl.uint64)
    return (product >> 32).to(tl.uint32), product.to(tl.uint32)


@triton.jit
def _philox_word_cuda(slot, token_step, epoch_kind, key0, key1):
    c0 = slot.to(tl.uint32)
    c1 = (tl.zeros(slot.shape, dtype=tl.uint32) + token_step).to(tl.uint32)
    c2 = (tl.zeros(slot.shape, dtype=tl.uint32) + epoch_kind).to(tl.uint32)
    c3 = tl.zeros(slot.shape, dtype=tl.uint32)
    k0 = (tl.zeros(slot.shape, dtype=tl.uint32) + key0).to(tl.uint32)
    k1 = (tl.zeros(slot.shape, dtype=tl.uint32) + key1).to(tl.uint32)
    for _ in tl.static_range(0, 10):
        hi0, lo0 = _mulhilo32_cuda(0xD2511F53, c0)
        hi1, lo1 = _mulhilo32_cuda(0xCD9E8D57, c2)
        c0, c1, c2, c3 = (
            hi1 ^ c1 ^ k0,
            lo1,
            hi0 ^ c3 ^ k1,
            lo0,
        )
        k0 += 0x9E3779B9
        k1 += 0xBB67AE85
    return c0


@triton.jit
def _mixture_categorical_kernel(
    slots_ptr,
    request_ids_ptr,
    resample_epochs_ptr,
    components_ptr,
    categorical_ptr,
    count,
    token_step,
    seed_low,
    seed_high,
    MIXTURE_WORD_THRESHOLD: tl.constexpr,
    COMPONENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    slots = tl.load(slots_ptr + offsets, mask=mask, other=0)
    request_ids = tl.load(request_ids_ptr + offsets, mask=mask, other=0).to(tl.uint64)
    resample_epoch = tl.load(
        resample_epochs_ptr + offsets, mask=mask, other=0
    ).to(tl.uint32)
    key0 = seed_low ^ request_ids.to(tl.uint32)
    key1 = seed_high ^ (request_ids >> 32).to(tl.uint32)
    categorical_word = _philox_word_cuda(
        slots, token_step, (resample_epoch << 8) ^ 2, key0, key1
    )
    component = tl.zeros((BLOCK,), dtype=tl.int32)
    if COMPONENTS == 2:
        mixture_word = _philox_word_cuda(
            slots, token_step, (resample_epoch << 8) ^ 1, key0, key1
        )
        component = (mixture_word > MIXTURE_WORD_THRESHOLD).to(tl.int32)
    categorical = (categorical_word.to(tl.float32) + 0.5) * (1.0 / 4294967296.0)
    tl.store(components_ptr + offsets, component, mask=mask)
    tl.store(categorical_ptr + offsets, categorical, mask=mask)
