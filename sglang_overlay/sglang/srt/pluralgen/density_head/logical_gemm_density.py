from __future__ import annotations

import torch
from sglang.srt.pluralgen.density_head.gemm_density import (
    density_count_from_logits,
)
from sglang.srt.pluralgen.density_head.interface import OffspringCountTable
from sglang.srt.pluralgen.density_head.rng import RNGContext
from sglang.srt.pluralgen.density_plan.ir import DensityPlan
from torch import nn


class LogicalGemmDensityHead(nn.Module):
    """Ablation that expands only the LM head to logical particle rows."""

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
        del max_multiplicity
        if int(multiplicity.sum().item()) != logical_particles:
            raise ValueError("multiplicity does not preserve the logical population")
        group_ids = torch.repeat_interleave(
            torch.arange(hidden.shape[0], device=hidden.device), multiplicity.long()
        )
        logits = (hidden[group_ids] @ lm_head_weight.T).float()
        expanded = density_count_from_logits(
            logits,
            torch.ones(logical_particles, dtype=torch.int32, device=hidden.device),
            logical_slot_ids,
            base_loglik[group_ids],
            plan,
            rng_context,
            logical_particles=logical_particles,
            max_multiplicity=1,
            group_request_ids=(
                None if group_request_ids is None else group_request_ids[group_ids]
            ),
            group_resample_epochs=(
                None
                if group_resample_epochs is None
                else group_resample_epochs[group_ids]
            ),
        )
        return _merge_logical_rows(expanded, group_ids, plan.support.vocab_size)


def _merge_logical_rows(
    expanded: OffspringCountTable,
    physical_group_ids: torch.Tensor,
    vocab_size: int,
) -> OffspringCountTable:
    physical_parent = physical_group_ids[expanded.parent_group]
    pair_ids = physical_parent * vocab_size + expanded.token_id
    slot_order = torch.argsort(expanded.child_slot_ids, stable=True)
    pair_order = slot_order[torch.argsort(pair_ids[slot_order], stable=True)]
    sorted_pairs = pair_ids[pair_order]
    unique_pairs, counts = torch.unique_consecutive(sorted_pairs, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    source = pair_order[starts]
    offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=counts.device),
            counts.to(torch.int64).cumsum(0),
        )
    )
    return OffspringCountTable(
        parent_group=torch.div(unique_pairs, vocab_size, rounding_mode="floor"),
        token_id=unique_pairs.remainder(vocab_size),
        count=counts.to(torch.int32),
        log_p=expanded.log_p[source],
        log_q=expanded.log_q[source],
        delta_log_weight=expanded.delta_log_weight[source],
        child_member_offsets=offsets,
        child_slot_ids=expanded.child_slot_ids[pair_order],
    )
