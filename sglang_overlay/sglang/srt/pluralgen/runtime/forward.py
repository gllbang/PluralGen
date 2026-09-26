from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Literal, Optional, Union

import torch
from sglang.srt.pluralgen.algorithms.config import ASMCConfig, PowerSMCConfig
from sglang.srt.pluralgen.density_head.interface import OffspringCountTable
from sglang.srt.pluralgen.density_head.rng import RNGContext
from sglang.srt.pluralgen.density_plan.compiler import DensityPlanCompiler
from sglang.srt.pluralgen.density_plan.ir import DensityBackend, DensityPlan
from sglang.srt.pluralgen.density_plan.shape_table import ShapeTable
from sglang.srt.pluralgen.runtime.state import FoldedParticleBatch


@dataclass(frozen=True)
class DensityCohort:
    """A contiguous group range that shares one token-step density plan."""

    group_start: int
    group_end: int
    plan: DensityPlan
    rng_context: RNGContext
    logical_particles: int
    max_multiplicity: int


@dataclass
class PluralGenForwardMetadata:
    batch: FoldedParticleBatch
    plan: DensityPlan
    rng_context: RNGContext
    logical_particles: int
    max_multiplicity: int
    algorithm_config: Optional[Union[ASMCConfig, PowerSMCConfig]] = None
    representation: Literal["folded", "explicit"] = "folded"
    shape_table: ShapeTable = field(default_factory=ShapeTable)
    density_cohorts: Optional[tuple[DensityCohort, ...]] = None
    persistent_folding: bool = True
    max_group_multiplicity: Optional[int] = None
    density_backend_override: Optional[DensityBackend] = None
    collect_density_timing: bool = False

    def merged_with(
        self, other: PluralGenForwardMetadata
    ) -> PluralGenForwardMetadata:
        """Merge disjoint requests while retaining token-step density semantics."""
        if self.algorithm_config != other.algorithm_config:
            raise ValueError("merged PluralGen batches need one algorithm config")
        if self.representation != other.representation:
            raise ValueError("merged PluralGen batches need one representation")
        if self.shape_table != other.shape_table:
            raise ValueError("merged PluralGen batches need one shape table")
        if self.persistent_folding != other.persistent_folding:
            raise ValueError("merged PluralGen batches need one folding mode")
        if self.max_group_multiplicity != other.max_group_multiplicity:
            raise ValueError("merged PluralGen batches need one folding cap")
        if self.density_backend_override != other.density_backend_override:
            raise ValueError("merged PluralGen batches need one density backend")
        if self.collect_density_timing != other.collect_density_timing:
            raise ValueError("merged PluralGen batches need one timing policy")
        if self.plan.support != other.plan.support:
            raise ValueError("merged PluralGen batches need one support")
        if self.rng_context.request_seed != other.rng_context.request_seed:
            raise ValueError("merged PluralGen batches need one request seed")
        batch = FoldedParticleBatch.concatenate((self.batch, other.batch))
        epoch = int(batch.group_resample_epochs().max().item())
        return self.for_next_step(batch, resample_epoch=epoch)

    def for_next_step(
        self, batch: FoldedParticleBatch, *, resample_epoch: Optional[int] = None
    ) -> PluralGenForwardMetadata:
        batch.validate()
        if batch.multiplicity.numel() == 0:
            raise ValueError("cannot build forward metadata for an empty active batch")
        max_multiplicity = int(batch.multiplicity.max().item())
        logical_particles = int(batch.multiplicity.sum().item())
        if self.algorithm_config is None:
            raise ValueError("scheduler advancement requires an algorithm config")
        compiler = DensityPlanCompiler(self.shape_table)
        cohorts = []
        group_start = 0
        groups = batch.multiplicity.numel()
        while group_start < groups:
            token_step = int(batch.token_step[group_start].item())
            group_end = group_start + 1
            while (
                group_end < groups
                and int(batch.token_step[group_end].item()) == token_step
            ):
                group_end += 1
            multiplicity = batch.multiplicity[group_start:group_end]
            cohort_max = int(multiplicity.max().item())
            cohort_logical = int(multiplicity.sum().item())
            if isinstance(self.algorithm_config, ASMCConfig):
                cohort_plan = compiler.compile_asmc(
                    self.algorithm_config,
                    self.plan.support,
                    token_step,
                    group_end - group_start,
                    cohort_max,
                    logical_particles=cohort_logical,
                )
            else:
                cohort_plan = compiler.compile_power_smc(
                    self.algorithm_config,
                    self.plan.support,
                    token_step,
                    group_end - group_start,
                    cohort_max,
                    logical_particles=cohort_logical,
                )
            if self.density_backend_override is not None:
                cohort_plan = replace(
                    cohort_plan, backend=self.density_backend_override
                )
            cohort_epoch = int(
                batch.group_resample_epochs()[group_start:group_end].max().item()
            )
            cohorts.append(
                DensityCohort(
                    group_start=group_start,
                    group_end=group_end,
                    plan=cohort_plan,
                    rng_context=RNGContext(
                        request_seed=self.rng_context.request_seed,
                        request_id=self.rng_context.request_id,
                        resample_epoch=cohort_epoch,
                        token_step=token_step,
                    ),
                    logical_particles=cohort_logical,
                    max_multiplicity=cohort_max,
                )
            )
            group_start = group_end

        for start, end in zip(
            batch.request_offsets[:-1].detach().cpu().tolist(),
            batch.request_offsets[1:].detach().cpu().tolist(),
            strict=True,
        ):
            if torch.unique(batch.token_step[start:end]).numel() != 1:
                raise ValueError("one request cannot contain mixed active token steps")

        first = cohorts[0]
        return PluralGenForwardMetadata(
            batch=batch,
            plan=first.plan,
            rng_context=RNGContext(
                request_seed=self.rng_context.request_seed,
                request_id=self.rng_context.request_id,
                resample_epoch=(
                    self.rng_context.resample_epoch
                    if resample_epoch is None
                    else resample_epoch
                ),
                token_step=first.rng_context.token_step,
            ),
            logical_particles=logical_particles,
            max_multiplicity=max_multiplicity,
            algorithm_config=self.algorithm_config,
            representation=self.representation,
            shape_table=self.shape_table,
            density_cohorts=tuple(cohorts) if len(cohorts) > 1 else None,
            persistent_folding=self.persistent_folding,
            max_group_multiplicity=self.max_group_multiplicity,
            density_backend_override=self.density_backend_override,
            collect_density_timing=self.collect_density_timing,
        )


def density_execution_stats(metadata: PluralGenForwardMetadata) -> dict:
    """Describe the rows and backends used by one density-head invocation."""

    if metadata.density_cohorts is None:
        backend = metadata.density_backend_override or metadata.plan.backend
        cohorts = (
            (
                backend,
                int(metadata.batch.multiplicity.numel()),
                int(metadata.logical_particles),
            ),
        )
    else:
        cohorts = tuple(
            (
                metadata.density_backend_override or cohort.plan.backend,
                cohort.group_end - cohort.group_start,
                cohort.logical_particles,
            )
            for cohort in metadata.density_cohorts
        )

    backend_counts = Counter(backend.value for backend, _, _ in cohorts)
    physical_rows_by_backend = Counter()
    logical_rows_by_backend = Counter()
    lm_head_rows_by_backend = Counter()
    for backend, physical_rows, logical_rows in cohorts:
        name = backend.value
        physical_rows_by_backend[name] += physical_rows
        logical_rows_by_backend[name] += logical_rows
        lm_head_rows_by_backend[name] += (
            logical_rows
            if backend is DensityBackend.LOGICAL_GEMM_DENSITY
            else physical_rows
        )
    return {
        "backend_counts": dict(backend_counts),
        "physical_rows_by_backend": dict(physical_rows_by_backend),
        "logical_rows_by_backend": dict(logical_rows_by_backend),
        "lm_head_rows_by_backend": dict(lm_head_rows_by_backend),
        "physical_rows": sum(physical_rows_by_backend.values()),
        "logical_rows": sum(logical_rows_by_backend.values()),
        "lm_head_rows": sum(lm_head_rows_by_backend.values()),
    }


def execute_density_cohorts(
    density_head,
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    metadata: PluralGenForwardMetadata,
) -> OffspringCountTable:
    """Execute density plans per token-step segment and restore global indices."""
    cohorts = metadata.density_cohorts
    if cohorts is None:
        plan = metadata.plan
        if metadata.density_backend_override is not None:
            plan = replace(plan, backend=metadata.density_backend_override)
        return density_head(
            hidden_states,
            lm_head_weight,
            metadata.batch.multiplicity,
            metadata.batch.logical_slot_ids,
            metadata.batch.base_loglik,
            plan,
            metadata.rng_context,
            logical_particles=metadata.logical_particles,
            max_multiplicity=metadata.max_multiplicity,
            group_request_ids=metadata.batch.request_id,
            group_resample_epochs=metadata.batch.group_resample_epochs(),
        )

    tables = []
    parent_offsets = []
    group_epochs = metadata.batch.group_resample_epochs()
    for cohort in cohorts:
        start, end = cohort.group_start, cohort.group_end
        slot_start = int(metadata.batch.member_offsets[start].item())
        slot_end = int(metadata.batch.member_offsets[end].item())
        tables.append(
            density_head(
                hidden_states[start:end],
                lm_head_weight,
                metadata.batch.multiplicity[start:end],
                metadata.batch.logical_slot_ids[slot_start:slot_end],
                metadata.batch.base_loglik[start:end],
                cohort.plan,
                cohort.rng_context,
                logical_particles=cohort.logical_particles,
                max_multiplicity=cohort.max_multiplicity,
                group_request_ids=metadata.batch.request_id[start:end],
                group_resample_epochs=group_epochs[start:end],
            )
        )
        parent_offsets.append(start)
    offspring = OffspringCountTable.concatenate(
        tuple(tables), parent_group_offsets=tuple(parent_offsets)
    )
    offspring.validate(metadata.logical_particles)
    return offspring
