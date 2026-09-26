from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Hashable, Optional, Sequence

from sglang.srt.pluralgen.density_head.rng import (
    DrawKind,
    RNGContext,
    counter_uniform,
)

AnswerParser = Callable[[tuple[int, ...]], Optional[Hashable]]


@dataclass(frozen=True)
class FinalParticleGroup:
    """A terminal unique trajectory and its compressed logical population."""

    trajectory: tuple[int, ...]
    multiplicity: int
    log_weight: float
    base_loglik: float

    def __post_init__(self) -> None:
        if self.multiplicity <= 0:
            raise ValueError("final groups require positive multiplicity")
        if math.isnan(self.log_weight) or math.isnan(self.base_loglik):
            raise ValueError("final group weights must not be NaN")


@dataclass(frozen=True)
class FinalOutput:
    answer: Optional[str]
    trajectory: tuple[int, ...]
    selected_group: int
    selected_group_mass: float
    answer_masses: dict[str, float]
    parsed_logical_particles: int
    logical_particles: int


def _normalized_group_masses(groups: Sequence[FinalParticleGroup]) -> list[float]:
    if not groups:
        raise ValueError("final reduction requires at least one particle group")
    log_masses = [math.log(group.multiplicity) + group.log_weight for group in groups]
    maximum = max(log_masses)
    if maximum == -math.inf:
        return [group.multiplicity / sum(g.multiplicity for g in groups) for group in groups]
    scaled = [math.exp(value - maximum) for value in log_masses]
    total = math.fsum(scaled)
    return [value / total for value in scaled]


def asmc_weighted_reduce(
    groups: Sequence[FinalParticleGroup],
    parse_answer: AnswerParser,
    *,
    target_alpha: float,
) -> FinalOutput:
    """Apply ASMC's weighted answer vote without expanding logical particles."""

    if target_alpha <= 0:
        raise ValueError("target_alpha must be positive")
    masses = _normalized_group_masses(groups)
    answer_groups: dict[str, list[int]] = {}
    answer_masses: dict[str, float] = {}
    parsed = 0
    for index, (group, mass) in enumerate(zip(groups, masses, strict=True)):
        answer = parse_answer(group.trajectory)
        if answer is None:
            continue
        key = str(answer).strip()
        parsed += group.multiplicity
        answer_groups.setdefault(key, []).append(index)
        answer_masses[key] = answer_masses.get(key, 0.0) + mass

    if answer_masses:
        # dict insertion order gives the reference implementation's stable tie break.
        answer = max(answer_masses, key=answer_masses.get)
        candidates = answer_groups[answer]
        selected = max(
            candidates,
            key=lambda index: target_alpha * groups[index].base_loglik,
        )
    else:
        answer = None
        selected = max(range(len(groups)), key=lambda index: groups[index].log_weight)

    return FinalOutput(
        answer=answer,
        trajectory=groups[selected].trajectory,
        selected_group=selected,
        selected_group_mass=masses[selected],
        answer_masses=answer_masses,
        parsed_logical_particles=parsed,
        logical_particles=sum(group.multiplicity for group in groups),
    )


def power_smc_weighted_reduce(
    groups: Sequence[FinalParticleGroup], rng_context: RNGContext
) -> FinalOutput:
    """Draw one Power-SMC trajectory from compressed final importance mass."""

    masses = _normalized_group_masses(groups)
    draw = counter_uniform(rng_context, 0, DrawKind.FINAL_REDUCER)
    cumulative = 0.0
    selected = len(groups) - 1
    for index, mass in enumerate(masses):
        cumulative += mass
        if draw < cumulative:
            selected = index
            break
    return FinalOutput(
        answer=None,
        trajectory=groups[selected].trajectory,
        selected_group=selected,
        selected_group_mass=masses[selected],
        answer_masses={},
        parsed_logical_particles=0,
        logical_particles=sum(group.multiplicity for group in groups),
    )
