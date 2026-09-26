from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.srt.pluralgen.density_head.interface import OffspringCountTable
from sglang.srt.pluralgen.density_head.rng import RNGContext
from sglang.srt.pluralgen.density_plan.ir import DensityPlan
from sglang.srt.pluralgen.runtime.state import FoldedParticleBatch


class DensityCountHead(Protocol):
    def __call__(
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
    ) -> OffspringCountTable: ...


@dataclass
class ParticleTokenStepOutput:
    batch: FoldedParticleBatch
    parent_group: torch.Tensor
    token_id: torch.Tensor


def advance_particle_token(
    batch: FoldedParticleBatch,
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    plan: DensityPlan,
    rng_context: RNGContext,
    density_head: DensityCountHead,
    *,
    logical_particles: int,
    max_multiplicity: int,
) -> ParticleTokenStepOutput:
    """Advance unique particle groups without expanding model or KV rows."""

    offspring = density_head(
        hidden,
        lm_head_weight,
        batch.multiplicity,
        batch.logical_slot_ids,
        batch.base_loglik,
        plan,
        rng_context,
        logical_particles=logical_particles,
        max_multiplicity=max_multiplicity,
        group_request_ids=batch.request_id,
        group_resample_epochs=batch.group_resample_epochs(),
    )
    return advance_from_offspring(batch, offspring, plan)


def advance_from_offspring(
    batch: FoldedParticleBatch,
    offspring: OffspringCountTable,
    plan: DensityPlan,
) -> ParticleTokenStepOutput:
    """Apply an MDH count table to the compressed particle state."""

    parent = offspring.parent_group
    token = offspring.token_id
    finished = batch.finished[parent]
    if plan.support.eos_token_ids:
        eos = torch.tensor(
            plan.support.eos_token_ids, dtype=token.dtype, device=token.device
        )
        finished = finished | torch.isin(token, eos)

    next_batch = FoldedParticleBatch(
        multiplicity=offspring.count,
        log_weight=batch.log_weight[parent] + offspring.delta_log_weight,
        base_loglik=batch.base_loglik[parent] + offspring.log_p,
        finished=finished,
        algorithm_state=batch.algorithm_state[parent],
        member_offsets=offspring.child_member_offsets,
        logical_slot_ids=offspring.child_slot_ids,
        request_id=batch.request_id[parent],
        token_step=batch.token_step[parent] + 1,
        resample_epoch=batch.group_resample_epochs()[parent],
    )
    return ParticleTokenStepOutput(
        batch=next_batch,
        parent_group=parent,
        token_id=token,
    )


def _expand_group_column(column: torch.Tensor, groups: int) -> torch.Tensor:
    if column.numel() == groups:
        return column
    if column.numel() == 1:
        return column.expand(groups)
    raise ValueError("group column must be scalar or align with folded groups")
