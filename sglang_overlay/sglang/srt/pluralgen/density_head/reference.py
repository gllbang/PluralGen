from __future__ import annotations

import math

import torch
from sglang.srt.pluralgen.density_head.interface import OffspringCountTable
from sglang.srt.pluralgen.density_head.rng import (
    DrawKind,
    RNGContext,
    counter_uniform,
)
from sglang.srt.pluralgen.density_plan.ir import DensityPlan


def evaluate_density(
    logits: torch.Tensor, plan: DensityPlan, base_loglik: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate full-support log p, log q, and weight increments in FP32/FP64."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape [U, V]")
    if base_loglik.ndim != 1 or base_loglik.numel() != logits.shape[0]:
        raise ValueError("base_loglik must have one value per unique row")
    work = logits if logits.dtype == torch.float64 else logits.float()
    work = plan.support.mask_logits(work, plan.generated_tokens)
    log_z1 = torch.logsumexp(work, dim=-1)
    log_p = work - log_z1[:, None]
    component_log_q = []
    for component in plan.components:
        scaled = work * component.beta
        log_z = torch.logsumexp(scaled, dim=-1)
        component_log_q.append(
            scaled - log_z[:, None] + component.log_mixture_weight
        )
    log_q = torch.logsumexp(torch.stack(component_log_q, dim=0), dim=0)
    delta = (
        plan.bridge_delta * base_loglik[:, None]
        + plan.target_alpha * log_p
        - log_q
    )
    return log_p, log_q, delta


def density_count_reference(
    logits: torch.Tensor,
    multiplicity: torch.Tensor,
    member_offsets: torch.Tensor,
    logical_slot_ids: torch.Tensor,
    base_loglik: torch.Tensor,
    plan: DensityPlan,
    rng_context: RNGContext,
) -> OffspringCountTable:
    """Exact semantic oracle. Production backends must match its distribution."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape [U, V]")
    unique_rows, vocab_size = logits.shape
    if plan.support.vocab_size != vocab_size:
        raise ValueError("plan vocabulary does not match logits")
    if multiplicity.numel() != unique_rows or base_loglik.numel() != unique_rows:
        raise ValueError("group metadata does not match unique rows")
    if member_offsets.numel() != unique_rows + 1:
        raise ValueError("member_offsets must have U+1 entries")
    logical_particles = int(multiplicity.sum().item())
    if logical_slot_ids.numel() != logical_particles:
        raise ValueError("logical slot count does not match multiplicity")
    expected_offsets = torch.cat(
        (torch.zeros(1, dtype=torch.long), multiplicity.long().cpu().cumsum(0))
    )
    if not torch.equal(member_offsets.long().cpu(), expected_offsets):
        raise ValueError("member_offsets do not encode multiplicity")

    log_p, log_q, delta = evaluate_density(logits, plan, base_loglik)
    masked_logits = plan.support.mask_logits(logits.float(), plan.generated_tokens)
    component_probabilities = [
        torch.softmax(masked_logits * component.beta, dim=-1)
        for component in plan.components
    ]
    mixture_weights = [math.exp(c.log_mixture_weight) for c in plan.components]

    rows: list[tuple[int, int, int]] = []
    for group in range(unique_rows):
        begin = int(member_offsets[group].item())
        end = int(member_offsets[group + 1].item())
        for position in range(begin, end):
            slot = int(logical_slot_ids[position].item())
            mixture_u = counter_uniform(rng_context, slot, DrawKind.MIXTURE)
            cumulative = 0.0
            component_index = len(plan.components) - 1
            for index, weight in enumerate(mixture_weights):
                cumulative += weight
                if mixture_u <= cumulative:
                    component_index = index
                    break
            categorical_u = counter_uniform(
                rng_context, slot, DrawKind.CATEGORICAL
            )
            cdf = component_probabilities[component_index][group].cumsum(0)
            token = int(
                torch.searchsorted(
                    cdf,
                    torch.tensor(categorical_u, device=cdf.device, dtype=cdf.dtype),
                ).item()
            )
            rows.append((group, token, slot))

    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    parents: list[int] = []
    tokens: list[int] = []
    counts: list[int] = []
    slots: list[int] = []
    offsets = [0]
    cursor = 0
    while cursor < len(rows):
        parent, token, _ = rows[cursor]
        next_cursor = cursor
        while next_cursor < len(rows) and rows[next_cursor][:2] == (parent, token):
            slots.append(rows[next_cursor][2])
            next_cursor += 1
        parents.append(parent)
        tokens.append(token)
        counts.append(next_cursor - cursor)
        offsets.append(next_cursor)
        cursor = next_cursor

    device = logits.device
    parent_tensor = torch.tensor(parents, dtype=torch.long, device=device)
    token_tensor = torch.tensor(tokens, dtype=torch.long, device=device)
    output = OffspringCountTable(
        parent_group=parent_tensor,
        token_id=token_tensor,
        count=torch.tensor(counts, dtype=torch.int32, device=device),
        log_p=log_p[parent_tensor, token_tensor],
        log_q=log_q[parent_tensor, token_tensor],
        delta_log_weight=delta[parent_tensor, token_tensor],
        child_member_offsets=torch.tensor(offsets, dtype=torch.long, device=device),
        child_slot_ids=torch.tensor(slots, dtype=torch.long, device=device),
    )
    output.validate(logical_particles)
    return output
