from __future__ import annotations

import math

from sglang.srt.pluralgen.algorithms.config import ASMCConfig, PowerSMCConfig
from sglang.srt.pluralgen.density_plan.ir import DensityComponent, DensityPlan
from sglang.srt.pluralgen.density_plan.shape_table import ShapeTable
from sglang.srt.pluralgen.density_plan.support import SupportDescriptor


class DensityPlanCompiler:
    def __init__(self, shape_table: ShapeTable | None = None):
        self.shape_table = shape_table or ShapeTable()

    def compile_asmc(
        self,
        config: ASMCConfig,
        support: SupportDescriptor,
        token_step: int,
        unique_rows: int,
        max_multiplicity: int,
        logical_particles: int | None = None,
    ) -> DensityPlan:
        progress = min(max(token_step, 0) / config.anneal_tokens, 1.0)
        cosine = 0.5 * (1.0 - math.cos(math.pi * progress))
        beta = config.proposal_beta_start + (
            config.proposal_beta_final - config.proposal_beta_start
        ) * cosine
        epsilon = config.defensive_epsilon
        backend = self.shape_table.select(
            unique_rows,
            max_multiplicity,
            2,
            logical_particles=logical_particles,
        )
        return DensityPlan(
            components=(
                DensityComponent(beta, math.log1p(-epsilon)),
                DensityComponent(1.0, math.log(epsilon)),
            ),
            target_alpha=config.target_alpha,
            previous_target_alpha=config.target_alpha,
            support=support,
            backend=backend,
            generated_tokens=max(token_step, 0),
            plan_id=1,
        )

    def compile_power_smc(
        self,
        config: PowerSMCConfig,
        support: SupportDescriptor,
        token_step: int,
        unique_rows: int,
        max_multiplicity: int,
        logical_particles: int | None = None,
    ) -> DensityPlan:
        alpha = self._linear_alpha(config, token_step)
        previous_alpha = self._linear_alpha(config, max(token_step - 1, 0))
        backend = self.shape_table.select(
            unique_rows,
            max_multiplicity,
            1,
            logical_particles=logical_particles,
        )
        return DensityPlan(
            components=(DensityComponent(alpha, 0.0),),
            target_alpha=alpha,
            previous_target_alpha=previous_alpha,
            support=support,
            backend=backend,
            generated_tokens=max(token_step, 0),
            plan_id=2,
        )

    @staticmethod
    def _linear_alpha(config: PowerSMCConfig, token_step: int) -> float:
        progress = min(max(token_step, 0) / config.alpha_ramp_tokens, 1.0)
        return config.alpha_start + (config.alpha_final - config.alpha_start) * progress
