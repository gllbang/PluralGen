from __future__ import annotations

import torch
from sglang.srt.pluralgen.density_head.folded_mass import FoldedMassHead
from sglang.srt.pluralgen.density_head.gemm_density import GemmDensityHead
from sglang.srt.pluralgen.density_head.interface import OffspringCountTable
from sglang.srt.pluralgen.density_head.logical_gemm_density import (
    LogicalGemmDensityHead,
)
from sglang.srt.pluralgen.density_head.rng import RNGContext
from sglang.srt.pluralgen.density_plan.ir import DensityBackend, DensityPlan
from torch import nn


class DensityHeadDispatcher(nn.Module):
    """Dispatch a compiled density plan without changing its semantics."""

    def __init__(self) -> None:
        super().__init__()
        self.folded_mass = FoldedMassHead()
        self.gemm_density = GemmDensityHead()
        self.logical_gemm_density = LogicalGemmDensityHead()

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
        arguments = dict(
            hidden=hidden,
            lm_head_weight=lm_head_weight,
            multiplicity=multiplicity,
            logical_slot_ids=logical_slot_ids,
            base_loglik=base_loglik,
            plan=plan,
            rng_context=rng_context,
            logical_particles=logical_particles,
            max_multiplicity=max_multiplicity,
            group_request_ids=group_request_ids,
            group_resample_epochs=group_resample_epochs,
        )
        if plan.backend in (DensityBackend.FUSED_ONE, DensityBackend.FOLDED_M):
            return self.folded_mass(**arguments)
        if plan.backend is DensityBackend.GEMM_DENSITY:
            return self.gemm_density(**arguments)
        if plan.backend is DensityBackend.LOGICAL_GEMM_DENSITY:
            return self.logical_gemm_density(**arguments)
        raise ValueError(f"unsupported density backend: {plan.backend}")
