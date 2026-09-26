from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from sglang.srt.pluralgen.density_head.interface import OffspringCountTable
from sglang.srt.pluralgen.density_head.rng import (
    DrawKind,
    RNGContext,
    counter_uniform_tensor,
)
from sglang.srt.pluralgen.density_plan.ir import DensityPlan
from torch import nn


class FoldedMassHead(nn.Module):
    """Fused LM-head, density normalizers, and multi-slot sampling."""

    def forward(
        self,
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        multiplicity: torch.Tensor,
        logical_slot_ids: torch.Tensor,
        base_loglik: torch.Tensor,
        plan: DensityPlan,
        rng_context: RNGContext,
        *,
        logical_particles: int,
        max_multiplicity: int,
        group_request_ids: torch.Tensor | None = None,
        group_resample_epochs: torch.Tensor | None = None,
    ) -> OffspringCountTable:
        if not hidden.is_cuda or not lm_head_weight.is_cuda:
            raise ValueError("FoldedMassHead requires CUDA tensors")
        if hidden.ndim != 2 or lm_head_weight.ndim != 2:
            raise ValueError("hidden and LM-head weight must be matrices")
        unique_rows, hidden_size = hidden.shape
        vocab_size, weight_hidden_size = lm_head_weight.shape
        if hidden_size != weight_hidden_size:
            raise ValueError("hidden size does not match LM-head weight")
        if vocab_size != plan.support.vocab_size:
            raise ValueError("plan vocabulary does not match LM-head weight")
        if len(plan.components) not in (1, 2):
            raise ValueError("FoldedMassHead supports one or two components")
        if multiplicity.numel() != unique_rows or base_loglik.numel() != unique_rows:
            raise ValueError("group metadata does not match unique rows")
        if logical_slot_ids.numel() != logical_particles:
            raise ValueError("logical_particles does not match slot metadata")

        mask_eos = (
            plan.generated_tokens < plan.support.min_new_tokens
            and bool(plan.support.eos_token_ids)
        )
        eos_token_ids = torch.tensor(
            plan.support.eos_token_ids if mask_eos else (0,),
            dtype=torch.int32,
            device=hidden.device,
        )

        slot_matrix, component_matrix, categorical_matrix = _route_slots_cuda(
            multiplicity,
            logical_slot_ids,
            plan,
            rng_context,
            unique_rows=unique_rows,
            logical_particles=logical_particles,
            max_multiplicity=max_multiplicity,
            group_request_ids=group_request_ids,
            group_resample_epochs=group_resample_epochs,
        )
        tile_size = 128
        vocab_tiles = triton.cdiv(vocab_size, tile_size)
        component_count = len(plan.components)
        normalizer_betas = plan.normalizer_betas
        normalizer_count = len(normalizer_betas)
        tile_max = torch.empty(
            (normalizer_count, vocab_tiles, unique_rows),
            dtype=torch.float32,
            device=hidden.device,
        )
        tile_sum = torch.empty_like(tile_max)
        beta0 = plan.components[0].beta
        beta1 = plan.components[-1].beta
        normalizer_beta0 = normalizer_betas[0]
        normalizer_beta1 = normalizer_betas[min(1, normalizer_count - 1)]
        normalizer_beta2 = normalizer_betas[min(2, normalizer_count - 1)]
        grid = (vocab_tiles, triton.cdiv(unique_rows, 8))
        _folded_mass_kernel[grid](
            lm_head_weight,
            hidden,
            eos_token_ids,
            tile_max,
            tile_sum,
            vocab_size,
            hidden_size,
            unique_rows,
            normalizer_beta0,
            normalizer_beta1,
            normalizer_beta2,
            NORMALIZERS=normalizer_count,
            EOS_COUNT=len(plan.support.eos_token_ids) if mask_eos else 0,
            BLOCK_V=tile_size,
            BLOCK_U=8,
            BLOCK_D=32,
            num_warps=8,
            num_stages=3,
        )

        normalizers = _reduce_tile_lse(tile_max, tile_sum)
        active = slot_matrix >= 0
        component_normalizer_indices = [
            normalizer_betas.index(component.beta) for component in plan.components
        ]
        if max_multiplicity <= 16:
            sampled_tiles = torch.zeros_like(component_matrix, dtype=torch.int32)
            local_uniforms = torch.zeros_like(categorical_matrix)
            _select_vocab_tiles_kernel[(unique_rows, component_count)](
                tile_max,
                tile_sum,
                normalizers,
                categorical_matrix,
                component_matrix,
                active,
                sampled_tiles,
                local_uniforms,
                vocab_tiles,
                unique_rows,
                C0_NORMALIZER=component_normalizer_indices[0],
                C1_NORMALIZER=component_normalizer_indices[-1],
                MAX_MULTIPLICITY=max_multiplicity,
                BLOCK_T=triton.next_power_of_2(vocab_tiles),
                BLOCK_M=triton.next_power_of_2(max_multiplicity),
                num_warps=8,
            )
        else:
            sampled_tiles, local_uniforms = _select_vocab_tiles(
                tile_max,
                tile_sum,
                normalizers,
                normalizer_betas,
                plan,
                component_matrix,
                categorical_matrix,
                active,
            )
        sampled_matrix = torch.empty_like(slot_matrix, dtype=torch.int32)
        sample_grid = (unique_rows * max_multiplicity,)
        _sample_selected_tiles_kernel[sample_grid](
            lm_head_weight,
            hidden,
            sampled_tiles,
            local_uniforms,
            component_matrix,
            active,
            eos_token_ids,
            sampled_matrix,
            vocab_size,
            hidden_size,
            beta0,
            beta1,
            MAX_MULTIPLICITY=max_multiplicity,
            EOS_COUNT=len(plan.support.eos_token_ids) if mask_eos else 0,
            BLOCK_V=tile_size,
            BLOCK_D=32,
            num_warps=4,
            num_stages=3,
        )
        group_matrix = torch.arange(
            unique_rows, dtype=torch.long, device=hidden.device
        )[:, None].expand_as(slot_matrix)
        group_ids = group_matrix[active]
        token_ids = sampled_matrix[active].long()
        active_slots = slot_matrix[active]
        parent_group, offspring_token, counts, pair_order = _merge_offspring(
            group_ids, token_ids, active_slots, vocab_size
        )

        selected_logits = torch.bmm(
            hidden[parent_group].unsqueeze(1),
            lm_head_weight[offspring_token].unsqueeze(2),
        ).flatten().float()
        log_p = selected_logits - normalizers[0][parent_group]
        if component_count == 1:
            component = plan.components[0]
            log_q = (
                selected_logits * component.beta
                - normalizers[component_normalizer_indices[0]][parent_group]
                + component.log_mixture_weight
            )
        else:
            component_log_q = torch.stack(
                [
                    selected_logits * component.beta
                    - normalizers[component_normalizer_indices[index]][parent_group]
                    + component.log_mixture_weight
                    for index, component in enumerate(plan.components)
                ]
            )
            log_q = torch.logsumexp(component_log_q, dim=0)
        delta = (
            plan.bridge_delta * base_loglik[parent_group].float()
            + plan.target_alpha * log_p
            - log_q
        )
        offsets = torch.cat(
            (
                torch.zeros(1, dtype=torch.long, device=hidden.device),
                counts.cumsum(0),
            )
        )
        return OffspringCountTable(
            parent_group=parent_group,
            token_id=offspring_token,
            count=counts.to(torch.int32),
            log_p=log_p,
            log_q=log_q,
            delta_log_weight=delta,
            child_member_offsets=offsets,
            child_slot_ids=active_slots[pair_order],
        )


def _route_slots(
    multiplicity: torch.Tensor,
    logical_slot_ids: torch.Tensor,
    plan: DensityPlan,
    rng_context: RNGContext,
    *,
    unique_rows: int,
    logical_particles: int,
    max_multiplicity: int,
    group_request_ids: torch.Tensor | None = None,
    group_resample_epochs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    group_ids = torch.repeat_interleave(
        torch.arange(unique_rows, device=multiplicity.device), multiplicity.long()
    )
    starts = torch.cumsum(multiplicity.long(), 0) - multiplicity.long()
    ranks = torch.arange(logical_particles, device=multiplicity.device) - torch.repeat_interleave(
        starts, multiplicity.long()
    )
    slot_matrix = torch.full(
        (unique_rows, max_multiplicity),
        -1,
        dtype=torch.long,
        device=multiplicity.device,
    )
    slot_matrix[group_ids, ranks] = logical_slot_ids
    mixture_cdf = torch.tensor(
        [math.exp(component.log_mixture_weight) for component in plan.components],
        dtype=torch.float64,
        device=multiplicity.device,
    ).cumsum(0)
    mixture_cdf[-1] = 1.0
    logical_request_ids = (
        None
        if group_request_ids is None
        else torch.repeat_interleave(group_request_ids, multiplicity.long())
    )
    logical_resample_epochs = (
        None
        if group_resample_epochs is None
        else torch.repeat_interleave(group_resample_epochs, multiplicity.long())
    )
    components = torch.searchsorted(
        mixture_cdf,
        counter_uniform_tensor(
            rng_context,
            logical_slot_ids,
            DrawKind.MIXTURE,
            request_ids=logical_request_ids,
            resample_epochs=logical_resample_epochs,
        ),
    ).to(torch.int32)
    component_matrix = torch.zeros_like(slot_matrix, dtype=torch.int32)
    component_matrix[group_ids, ranks] = components
    categorical_matrix = torch.zeros_like(slot_matrix, dtype=torch.float32)
    categorical_matrix[group_ids, ranks] = counter_uniform_tensor(
        rng_context,
        logical_slot_ids,
        DrawKind.CATEGORICAL,
        request_ids=logical_request_ids,
        resample_epochs=logical_resample_epochs,
    ).float()
    return slot_matrix, component_matrix, categorical_matrix


def _route_slots_cuda(
    multiplicity: torch.Tensor,
    logical_slot_ids: torch.Tensor,
    plan: DensityPlan,
    rng_context: RNGContext,
    *,
    unique_rows: int,
    logical_particles: int,
    max_multiplicity: int,
    group_request_ids: torch.Tensor | None = None,
    group_resample_epochs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del logical_particles
    multiplicity_long = multiplicity.long()
    starts = torch.cumsum(multiplicity_long, dim=0) - multiplicity_long
    slot_matrix = torch.full(
        (unique_rows, max_multiplicity),
        -1,
        dtype=torch.long,
        device=multiplicity.device,
    )
    component_matrix = torch.zeros_like(slot_matrix, dtype=torch.int32)
    categorical_matrix = torch.zeros_like(slot_matrix, dtype=torch.float32)
    first_component_weight = math.exp(plan.components[0].log_mixture_weight)
    mixture_word_threshold = max(
        0, min(0xFFFFFFFF, math.floor(first_component_weight * 2**32 - 0.5))
    )
    request_ids = (
        torch.full_like(multiplicity, rng_context.request_id, dtype=torch.int64)
        if group_request_ids is None
        else group_request_ids.to(device=multiplicity.device, dtype=torch.int64)
    )
    resample_epochs = (
        torch.full_like(multiplicity, rng_context.resample_epoch, dtype=torch.int64)
        if group_resample_epochs is None
        else group_resample_epochs.to(device=multiplicity.device, dtype=torch.int64)
    )
    if request_ids.shape != multiplicity.shape or resample_epochs.shape != multiplicity.shape:
        raise ValueError("per-group RNG metadata has the wrong shape")
    _route_slots_philox_kernel[(unique_rows,)](
        multiplicity,
        starts,
        logical_slot_ids,
        request_ids,
        resample_epochs,
        slot_matrix,
        component_matrix,
        categorical_matrix,
        rng_context.token_step & 0xFFFFFFFF,
        rng_context.request_seed & 0xFFFFFFFF,
        (rng_context.request_seed >> 32) & 0xFFFFFFFF,
        MIXTURE_WORD_THRESHOLD=mixture_word_threshold,
        COMPONENTS=len(plan.components),
        MAX_MULTIPLICITY=max_multiplicity,
        BLOCK_M=triton.next_power_of_2(max_multiplicity),
        num_warps=4,
    )
    return slot_matrix, component_matrix, categorical_matrix


def _reduce_tile_lse(tile_max: torch.Tensor, tile_sum: torch.Tensor) -> torch.Tensor:
    global_max = tile_max.max(dim=1).values
    total = torch.sum(tile_sum * torch.exp(tile_max - global_max[:, None, :]), dim=1)
    return global_max + torch.log(total)


def _select_vocab_tiles(
    tile_max: torch.Tensor,
    tile_sum: torch.Tensor,
    normalizers: torch.Tensor,
    normalizer_betas: tuple[float, ...],
    plan: DensityPlan,
    component_matrix: torch.Tensor,
    categorical_matrix: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    selected_tiles = torch.zeros_like(component_matrix, dtype=torch.long)
    local_uniforms = torch.zeros_like(categorical_matrix)
    for component_index, component in enumerate(plan.components):
        normalizer_index = normalizer_betas.index(component.beta)
        tile_probability = torch.exp(
            tile_max[normalizer_index]
            + torch.log(tile_sum[normalizer_index])
            - normalizers[normalizer_index][None, :]
        ).T.contiguous()
        tile_cdf = tile_probability.cumsum(dim=-1)
        tile_cdf[:, -1] = 1.0
        tiles = torch.searchsorted(
            tile_cdf, categorical_matrix.contiguous()
        ).clamp_max(tile_cdf.shape[1] - 1)
        cdf_at = tile_cdf.gather(1, tiles)
        cdf_before = torch.where(
            tiles > 0,
            tile_cdf.gather(1, (tiles - 1).clamp_min(0)),
            0.0,
        )
        within_tile = (categorical_matrix - cdf_before) / (cdf_at - cdf_before)
        component_active = active & (component_matrix == component_index)
        selected_tiles[component_active] = tiles[component_active]
        local_uniforms[component_active] = within_tile[component_active]
    return selected_tiles, local_uniforms


def _merge_offspring(
    group_ids: torch.Tensor,
    token_ids: torch.Tensor,
    slot_ids: torch.Tensor,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pair_ids = group_ids * vocab_size + token_ids
    slot_order = torch.argsort(slot_ids, stable=True)
    pair_order = slot_order[torch.argsort(pair_ids[slot_order], stable=True)]
    unique_pairs, counts = torch.unique_consecutive(
        pair_ids[pair_order], return_counts=True
    )
    parent_group = torch.div(unique_pairs, vocab_size, rounding_mode="floor")
    offspring_token = unique_pairs.remainder(vocab_size)
    return parent_group, offspring_token, counts, pair_order


@triton.jit
def _mulhilo32_triton(a: tl.constexpr, b):
    product = tl.full(b.shape, a, tl.uint64) * b.to(tl.uint64)
    return (product >> 32).to(tl.uint32), product.to(tl.uint32)


@triton.jit
def _philox_word_triton(slot, token_step, epoch_kind, key0, key1):
    c0 = slot.to(tl.uint32)
    c1 = (tl.zeros(slot.shape, dtype=tl.uint32) + token_step).to(tl.uint32)
    c2 = (tl.zeros(slot.shape, dtype=tl.uint32) + epoch_kind).to(tl.uint32)
    c3 = tl.zeros(slot.shape, dtype=tl.uint32)
    k0 = (tl.zeros(slot.shape, dtype=tl.uint32) + key0).to(tl.uint32)
    k1 = (tl.zeros(slot.shape, dtype=tl.uint32) + key1).to(tl.uint32)
    for _ in tl.static_range(0, 10):
        hi0, lo0 = _mulhilo32_triton(0xD2511F53, c0)
        hi1, lo1 = _mulhilo32_triton(0xCD9E8D57, c2)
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
def _route_slots_philox_kernel(
    multiplicity_ptr,
    starts_ptr,
    logical_slot_ids_ptr,
    request_ids_ptr,
    resample_epochs_ptr,
    slot_matrix_ptr,
    component_matrix_ptr,
    categorical_matrix_ptr,
    token_step,
    seed_low,
    seed_high,
    MIXTURE_WORD_THRESHOLD: tl.constexpr,
    COMPONENTS: tl.constexpr,
    MAX_MULTIPLICITY: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    group = tl.program_id(0)
    offsets_m = tl.arange(0, BLOCK_M)
    multiplicity = tl.load(multiplicity_ptr + group)
    active = offsets_m < multiplicity
    start = tl.load(starts_ptr + group)
    request_id = tl.load(request_ids_ptr + group).to(tl.uint64)
    resample_epoch = tl.load(resample_epochs_ptr + group).to(tl.uint32)
    key0 = seed_low ^ request_id.to(tl.uint32)
    key1 = seed_high ^ (request_id >> 32).to(tl.uint32)
    slots = tl.load(
        logical_slot_ids_ptr + start + offsets_m, mask=active, other=0
    )
    mixture_word = _philox_word_triton(
        slots,
        token_step,
        (resample_epoch << 8) ^ 1,
        key0,
        key1,
    )
    categorical_word = _philox_word_triton(
        slots,
        token_step,
        (resample_epoch << 8) ^ 2,
        key0,
        key1,
    )
    component = tl.zeros((BLOCK_M,), dtype=tl.int32)
    if COMPONENTS == 2:
        component = (mixture_word > MIXTURE_WORD_THRESHOLD).to(tl.int32)
    categorical = (categorical_word.to(tl.float32) + 0.5) * (1.0 / 4294967296.0)
    output_offsets = group * MAX_MULTIPLICITY + offsets_m
    tl.store(slot_matrix_ptr + output_offsets, slots, mask=active)
    tl.store(component_matrix_ptr + output_offsets, component, mask=active)
    tl.store(categorical_matrix_ptr + output_offsets, categorical, mask=active)


@triton.jit
def _select_vocab_tiles_kernel(
    tile_max_ptr,
    tile_sum_ptr,
    normalizers_ptr,
    categorical_ptr,
    components_ptr,
    active_ptr,
    selected_tiles_ptr,
    local_uniforms_ptr,
    vocab_tiles,
    unique_rows,
    C0_NORMALIZER: tl.constexpr,
    C1_NORMALIZER: tl.constexpr,
    MAX_MULTIPLICITY: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    group = tl.program_id(0)
    component_index = tl.program_id(1)
    normalizer_index = tl.where(
        component_index == 0, C0_NORMALIZER, C1_NORMALIZER
    )
    offsets_t = tl.arange(0, BLOCK_T)
    mask_t = offsets_t < vocab_tiles
    summary_offsets = (
        normalizer_index * vocab_tiles * unique_rows
        + offsets_t * unique_rows
        + group
    )
    tile_max = tl.load(tile_max_ptr + summary_offsets, mask=mask_t, other=0.0)
    tile_sum = tl.load(tile_sum_ptr + summary_offsets, mask=mask_t, other=0.0)
    log_z = tl.load(normalizers_ptr + normalizer_index * unique_rows + group)
    probability = tl.where(mask_t, tile_sum * tl.exp(tile_max - log_z), 0.0)
    probability /= tl.sum(probability, axis=0)
    cdf = tl.cumsum(probability, axis=0)

    offsets_m = tl.arange(0, BLOCK_M)
    metadata_offsets = group * MAX_MULTIPLICITY + offsets_m
    mask_m = offsets_m < MAX_MULTIPLICITY
    active = tl.load(active_ptr + metadata_offsets, mask=mask_m, other=0)
    component = tl.load(components_ptr + metadata_offsets, mask=mask_m, other=-1)
    component_active = mask_m & active & (component == component_index)
    threshold = tl.load(
        categorical_ptr + metadata_offsets, mask=component_active, other=0.0
    )
    selected_tile = tl.sum(
        cdf[None, :] < threshold[:, None], axis=1
    )
    prefix_mass = tl.sum(
        tl.where(offsets_t[None, :] < selected_tile[:, None], probability[None, :], 0.0),
        axis=1,
    )
    selected_mass = tl.sum(
        tl.where(offsets_t[None, :] == selected_tile[:, None], probability[None, :], 0.0),
        axis=1,
    )
    local_uniform = (threshold - prefix_mass) / selected_mass
    tl.store(selected_tiles_ptr + metadata_offsets, selected_tile, mask=component_active)
    tl.store(local_uniforms_ptr + metadata_offsets, local_uniform, mask=component_active)


@triton.jit
def _folded_mass_kernel(
    weights_ptr,
    hidden_ptr,
    eos_token_ids_ptr,
    tile_max_ptr,
    tile_sum_ptr,
    vocab_size,
    hidden_size: tl.constexpr,
    unique_rows,
    normalizer_beta0,
    normalizer_beta1,
    normalizer_beta2,
    NORMALIZERS: tl.constexpr,
    EOS_COUNT: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_U: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_v = tl.program_id(0)
    pid_u = tl.program_id(1)
    offsets_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    offsets_u = pid_u * BLOCK_U + tl.arange(0, BLOCK_U)
    mask_v = offsets_v < vocab_size
    for eos_index in tl.static_range(0, EOS_COUNT):
        eos_token_id = tl.load(eos_token_ids_ptr + eos_index)
        mask_v = mask_v & (offsets_v != eos_token_id)
    mask_u = offsets_u < unique_rows
    logits = tl.zeros((BLOCK_V, BLOCK_U), dtype=tl.float32)
    for d_start in range(0, hidden_size, BLOCK_D):
        offsets_d = d_start + tl.arange(0, BLOCK_D)
        weights = tl.load(
            weights_ptr + offsets_v[:, None] * hidden_size + offsets_d[None, :],
            mask=mask_v[:, None],
            other=0.0,
        )
        hidden = tl.load(
            hidden_ptr + offsets_u[:, None] * hidden_size + offsets_d[None, :],
            mask=mask_u[:, None],
            other=0.0,
        )
        logits = tl.dot(weights, tl.trans(hidden), acc=logits)
    logits = logits.to(tl.bfloat16).to(tl.float32)
    logits = tl.where(mask_v[:, None], logits, -float("inf"))
    vocab_tiles = tl.cdiv(vocab_size, BLOCK_V)

    scaled0 = logits * normalizer_beta0
    max0 = tl.max(scaled0, axis=0)
    sum0 = tl.sum(tl.exp(scaled0 - max0[None, :]), axis=0)
    lse_offset0 = pid_v * unique_rows + offsets_u
    tl.store(tile_max_ptr + lse_offset0, max0, mask=mask_u)
    tl.store(tile_sum_ptr + lse_offset0, sum0, mask=mask_u)
    if NORMALIZERS >= 2:
        scaled1 = logits * normalizer_beta1
        max1 = tl.max(scaled1, axis=0)
        sum1 = tl.sum(tl.exp(scaled1 - max1[None, :]), axis=0)
        lse_offset1 = vocab_tiles * unique_rows + lse_offset0
        tl.store(tile_max_ptr + lse_offset1, max1, mask=mask_u)
        tl.store(tile_sum_ptr + lse_offset1, sum1, mask=mask_u)
    if NORMALIZERS == 3:
        scaled2 = logits * normalizer_beta2
        max2 = tl.max(scaled2, axis=0)
        sum2 = tl.sum(tl.exp(scaled2 - max2[None, :]), axis=0)
        lse_offset2 = 2 * vocab_tiles * unique_rows + lse_offset0
        tl.store(tile_max_ptr + lse_offset2, max2, mask=mask_u)
        tl.store(tile_sum_ptr + lse_offset2, sum2, mask=mask_u)



@triton.jit
def _sample_selected_tiles_kernel(
    weights_ptr,
    hidden_ptr,
    selected_tiles_ptr,
    local_uniforms_ptr,
    components_ptr,
    active_ptr,
    eos_token_ids_ptr,
    sampled_tokens_ptr,
    vocab_size,
    hidden_size: tl.constexpr,
    beta0,
    beta1,
    MAX_MULTIPLICITY: tl.constexpr,
    EOS_COUNT: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    group = pid // MAX_MULTIPLICITY
    sample_index = pid % MAX_MULTIPLICITY
    metadata_offset = group * MAX_MULTIPLICITY + sample_index
    active = tl.load(active_ptr + metadata_offset)
    tile = tl.load(selected_tiles_ptr + metadata_offset)
    component = tl.load(components_ptr + metadata_offset)
    threshold = tl.load(local_uniforms_ptr + metadata_offset)
    offsets_v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_v = (offsets_v < vocab_size) & active
    for eos_index in tl.static_range(0, EOS_COUNT):
        eos_token_id = tl.load(eos_token_ids_ptr + eos_index)
        mask_v = mask_v & (offsets_v != eos_token_id)
    logits = tl.zeros((BLOCK_V,), dtype=tl.float32)
    for d_start in range(0, hidden_size, BLOCK_D):
        offsets_d = d_start + tl.arange(0, BLOCK_D)
        weights = tl.load(
            weights_ptr + offsets_v[:, None] * hidden_size + offsets_d[None, :],
            mask=mask_v[:, None],
            other=0.0,
        )
        hidden = tl.load(hidden_ptr + group * hidden_size + offsets_d)
        logits += tl.sum(weights * hidden[None, :], axis=1)
    logits = logits.to(tl.bfloat16).to(tl.float32)
    beta = tl.where(component == 0, beta0, beta1)
    scaled = tl.where(mask_v, logits * beta, -float("inf"))
    tile_max = tl.max(scaled, axis=0)
    probability = tl.exp(scaled - tile_max)
    probability /= tl.sum(probability, axis=0)
    cdf = tl.cumsum(probability, axis=0)
    local_index = tl.sum(cdf < threshold, axis=0)
    token = tile * BLOCK_V + local_index
    tl.store(sampled_tokens_ptr + metadata_offset, token, mask=active)
