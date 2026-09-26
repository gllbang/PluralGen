from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from sglang.srt.pluralgen.density_plan.support import SupportDescriptor


class DensityBackend(str, Enum):
    FUSED_ONE = "fused_one"
    FOLDED_M = "folded_m"
    GEMM_DENSITY = "gemm_density"
    LOGICAL_GEMM_DENSITY = "logical_gemm_density"


@dataclass(frozen=True)
class DensityComponent:
    beta: float
    log_mixture_weight: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("density beta must be finite and positive")
        if not math.isfinite(self.log_mixture_weight):
            raise ValueError("mixture log weight must be finite")


@dataclass(frozen=True)
class DensityPlan:
    components: tuple[DensityComponent, ...]
    target_alpha: float
    previous_target_alpha: float
    support: SupportDescriptor
    backend: DensityBackend
    generated_tokens: int = 0
    vocab_tile: int = 1024
    plan_id: int = 0

    def __post_init__(self) -> None:
        if not self.components:
            raise ValueError("a density plan needs at least one proposal component")
        if len(self.components) > 2:
            raise ValueError("PluralGen currently supports one or two components")
        if not math.isfinite(self.target_alpha) or self.target_alpha <= 0:
            raise ValueError("target alpha must be finite and positive")
        if not math.isfinite(self.previous_target_alpha):
            raise ValueError("previous target alpha must be finite")
        if self.vocab_tile <= 0:
            raise ValueError("vocab_tile must be positive")
        if self.generated_tokens < 0:
            raise ValueError("generated_tokens must be non-negative")
        mixture_sum = sum(math.exp(c.log_mixture_weight) for c in self.components)
        if not math.isclose(mixture_sum, 1.0, rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError(f"proposal mixture weights sum to {mixture_sum}, not one")

    @property
    def normalizer_betas(self) -> tuple[float, ...]:
        return tuple(dict.fromkeys((1.0, *(c.beta for c in self.components))))

    @property
    def bridge_delta(self) -> float:
        return self.target_alpha - self.previous_target_alpha
