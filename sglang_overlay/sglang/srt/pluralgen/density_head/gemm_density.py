from __future__ import annotations

import math

import torch
from sglang.srt.pluralgen.density_head.interface import OffspringCountTable
from sglang.srt.pluralgen.density_head.rng import (
    RNGContext,
    mixture_categorical_tensor,
)
from sglang.srt.pluralgen.density_plan.ir import DensityPlan
from torch import nn


class GemmDensityHead(nn.Module):
    """Exact [U,V] fallback and strong explicit-head baseline."""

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
        if hidden.ndim != 2 or lm_head_weight.ndim != 2:
            raise ValueError("hidden and lm_head_weight must be matrices")
        if hidden.shape[1] != lm_head_weight.shape[1]:
            raise ValueError("hidden size does not match LM-head weight")
        logits = (hidden @ lm_head_weight.T).float()
        return density_count_from_logits(
            logits,
            multiplicity,
            logical_slot_ids,
            base_loglik,
            plan,
            rng_context,
            logical_particles=logical_particles,
            max_multiplicity=max_multiplicity,
            group_request_ids=group_request_ids,
            group_resample_epochs=group_resample_epochs,
        )


def density_count_from_logits(
    logits: torch.Tensor,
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
    """Count offspring on device without materializing logical-particle logits."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape [U, V]")
    unique_rows, vocab_size = logits.shape
    if vocab_size != plan.support.vocab_size:
        raise ValueError("plan vocabulary does not match logits")
    if logical_slot_ids.numel() != logical_particles:
        raise ValueError("logical_particles does not match slot metadata")
    if max_multiplicity <= 0:
        raise ValueError("max_multiplicity must be positive")

    device = logits.device
    work = plan.support.mask_logits(logits.float(), plan.generated_tokens)
    if max_multiplicity == 1 and logical_particles == unique_rows:
        return _density_count_unit_multiplicity(
            work,
            logical_slot_ids,
            base_loglik,
            plan,
            rng_context,
            group_request_ids=group_request_ids,
            group_resample_epochs=group_resample_epochs,
        )
    group_ids = torch.repeat_interleave(
        torch.arange(unique_rows, device=device, dtype=torch.long), multiplicity.long()
    )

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
    component_ids, categorical_uniform = mixture_categorical_tensor(
        rng_context,
        logical_slot_ids,
        math.exp(plan.components[0].log_mixture_weight),
        len(plan.components),
        request_ids=logical_request_ids,
        resample_epochs=logical_resample_epochs,
    )

    component_count = len(plan.components)
    if component_count == 1:
        starts = torch.cumsum(multiplicity.long(), 0) - multiplicity.long()
        ranks = torch.arange(
            logical_particles, device=device
        ) - torch.repeat_interleave(starts, multiplicity.long())
        threshold_rows = torch.full(
            (unique_rows, max_multiplicity),
            2.0,
            dtype=torch.float32,
            device=device,
        )
        threshold_rows[group_ids, ranks] = categorical_uniform
        component = plan.components[0]
        scaled = work * component.beta
        normalizers = [torch.logsumexp(scaled, dim=-1)]
        cdf = torch.softmax(scaled, dim=-1).cumsum(-1)
        cdf[:, -1] = 1.0
        token_matrix = torch.searchsorted(cdf.contiguous(), threshold_rows.contiguous())
        token_ids = token_matrix[group_ids, ranks]
    else:
        route_ids = component_ids * unique_rows + group_ids
        route_order = torch.argsort(route_ids, stable=True)
        sorted_routes = route_ids[route_order]
        route_counts = torch.bincount(
            sorted_routes, minlength=component_count * unique_rows
        )
        route_starts = torch.cumsum(route_counts, 0) - route_counts
        ranks = torch.arange(
            logical_particles, device=device
        ) - torch.repeat_interleave(route_starts, route_counts)
        threshold_rows = torch.full(
            (component_count * unique_rows, max_multiplicity),
            2.0,
            dtype=torch.float32,
            device=device,
        )
        threshold_rows[sorted_routes, ranks] = categorical_uniform[route_order]

        sorted_tokens = torch.empty(logical_particles, dtype=torch.long, device=device)
        sorted_components = component_ids[route_order]
        sorted_groups = group_ids[route_order]
        normalizers = []
        for component_index, component in enumerate(plan.components):
            scaled = work * component.beta
            normalizers.append(torch.logsumexp(scaled, dim=-1))
            cdf = torch.softmax(scaled, dim=-1).cumsum(-1)
            cdf[:, -1] = 1.0
            component_thresholds = threshold_rows[
                component_index * unique_rows : (component_index + 1) * unique_rows
            ].contiguous()
            token_matrix = torch.searchsorted(cdf.contiguous(), component_thresholds)
            component_mask = sorted_components == component_index
            sorted_tokens[component_mask] = token_matrix[
                sorted_groups[component_mask], ranks[component_mask]
            ]

        token_ids = torch.empty_like(sorted_tokens)
        token_ids[route_order] = sorted_tokens
    pair_ids = group_ids * vocab_size + token_ids
    slot_order = torch.argsort(logical_slot_ids, stable=True)
    pair_order = slot_order[torch.argsort(pair_ids[slot_order], stable=True)]
    sorted_pairs = pair_ids[pair_order]
    unique_pairs, counts = torch.unique_consecutive(sorted_pairs, return_counts=True)
    parent_group = torch.div(unique_pairs, vocab_size, rounding_mode="floor")
    offspring_token = unique_pairs.remainder(vocab_size)

    selected_logits = work[parent_group, offspring_token]
    log_z1 = torch.logsumexp(work, dim=-1)
    log_p = selected_logits - log_z1[parent_group]
    if component_count == 1:
        component = plan.components[0]
        log_q = (
            selected_logits * component.beta
            - normalizers[0][parent_group]
            + component.log_mixture_weight
        )
    else:
        selected_component_log_q = torch.stack(
            [
                selected_logits * component.beta
                - normalizers[index][parent_group]
                + component.log_mixture_weight
                for index, component in enumerate(plan.components)
            ],
            dim=0,
        )
        log_q = torch.logsumexp(selected_component_log_q, dim=0)
    delta = (
        plan.bridge_delta * base_loglik[parent_group].float()
        + plan.target_alpha * log_p
        - log_q
    )
    child_offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.long, device=device),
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
        child_member_offsets=child_offsets,
        child_slot_ids=logical_slot_ids[pair_order],
    )


def _density_count_unit_multiplicity(
    work: torch.Tensor,
    logical_slot_ids: torch.Tensor,
    base_loglik: torch.Tensor,
    plan: DensityPlan,
    rng_context: RNGContext,
    *,
    group_request_ids: torch.Tensor | None,
    group_resample_epochs: torch.Tensor | None,
) -> OffspringCountTable:
    """Avoid sorting and regrouping when every physical row owns one slot."""
    unique_rows = work.shape[0]
    component_ids, categorical_uniform = mixture_categorical_tensor(
        rng_context,
        logical_slot_ids,
        math.exp(plan.components[0].log_mixture_weight),
        len(plan.components),
        request_ids=group_request_ids,
        resample_epochs=group_resample_epochs,
    )
    component_ids = component_ids.long()
    normalizers = [
        torch.logsumexp(work * component.beta, dim=-1) for component in plan.components
    ]
    betas = torch.tensor(
        [component.beta for component in plan.components],
        dtype=torch.float32,
        device=work.device,
    )
    sampling_logits = work * betas[component_ids, None]
    cdf = torch.softmax(sampling_logits, dim=-1).cumsum(-1)
    cdf[:, -1] = 1.0
    token_ids = torch.searchsorted(
        cdf.contiguous(), categorical_uniform[:, None]
    ).squeeze(1)
    parent_group = torch.arange(unique_rows, dtype=torch.long, device=work.device)
    selected_logits = work[parent_group, token_ids]
    log_p = selected_logits - torch.logsumexp(work, dim=-1)
    component_log_q = torch.stack(
        [
            selected_logits * component.beta
            - normalizers[index]
            + component.log_mixture_weight
            for index, component in enumerate(plan.components)
        ]
    )
    log_q = torch.logsumexp(component_log_q, dim=0)
    delta = plan.bridge_delta * base_loglik.float() + plan.target_alpha * log_p - log_q
    return OffspringCountTable(
        parent_group=parent_group,
        token_id=token_ids,
        count=torch.ones(unique_rows, dtype=torch.int32, device=work.device),
        log_p=log_p,
        log_q=log_q,
        delta_log_weight=delta,
        child_member_offsets=torch.arange(
            unique_rows + 1, dtype=torch.long, device=work.device
        ),
        child_slot_ids=logical_slot_ids,
    )
