from __future__ import annotations

from dataclasses import dataclass


def _validate_full_support(top_k: int, top_p: float, repetition_penalty: float) -> None:
    if top_k != 0 or top_p != 1.0 or repetition_penalty != 1.0:
        raise ValueError(
            "PluralGen main algorithms require top_k=0, top_p=1, and "
            "repetition_penalty=1 to preserve full support"
        )


@dataclass(frozen=True)
class ASMCConfig:
    target_alpha: float = 4.0
    proposal_beta_start: float = 1.5
    proposal_beta_final: float = 4.0
    anneal_tokens: int = 1024
    defensive_epsilon: float = 0.05
    block_size: int = 32
    ess_threshold: float = 0.5
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0

    def __post_init__(self) -> None:
        _validate_full_support(self.top_k, self.top_p, self.repetition_penalty)
        if self.target_alpha <= 0 or self.proposal_beta_start <= 0:
            raise ValueError("ASMC powers must be positive")
        if self.proposal_beta_final <= 0 or self.anneal_tokens <= 0:
            raise ValueError("ASMC schedule is invalid")
        if not 0 < self.defensive_epsilon < 1:
            raise ValueError("defensive_epsilon must be strictly between zero and one")
        if self.block_size <= 0 or not 0 < self.ess_threshold <= 1:
            raise ValueError("ASMC resampling configuration is invalid")


@dataclass(frozen=True)
class PowerSMCConfig:
    alpha_start: float = 1.0
    alpha_final: float = 4.0
    alpha_ramp_tokens: int = 400
    block_size: int = 64
    ess_threshold: float = 0.5
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0

    def __post_init__(self) -> None:
        _validate_full_support(self.top_k, self.top_p, self.repetition_penalty)
        if self.alpha_start <= 0 or self.alpha_final <= 0:
            raise ValueError("Power-SMC powers must be positive")
        if self.alpha_ramp_tokens <= 0 or self.block_size <= 0:
            raise ValueError("Power-SMC schedule is invalid")
        if not 0 < self.ess_threshold <= 1:
            raise ValueError("ess_threshold must be in (0, 1]")
