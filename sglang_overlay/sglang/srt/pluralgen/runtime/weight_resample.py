from __future__ import annotations

import torch
from sglang.srt.pluralgen.density_head.rng import (
    DrawKind,
    RNGContext,
    counter_uniform,
)


def compressed_ess(multiplicity: torch.Tensor, log_weight: torch.Tensor) -> torch.Tensor:
    if multiplicity.shape != log_weight.shape or multiplicity.ndim != 1:
        raise ValueError("multiplicity and log_weight must be one-dimensional peers")
    if multiplicity.numel() == 0 or (multiplicity <= 0).any():
        raise ValueError("compressed population must contain positive multiplicities")
    work = log_weight.double()
    maximum = work.max()
    shifted = torch.exp(work - maximum)
    counts = multiplicity.double()
    sum_one = torch.sum(counts * shifted)
    sum_two = torch.sum(counts * shifted.square())
    return (sum_one.square() / sum_two).to(log_weight.dtype)


def systematic_offspring_counts(
    multiplicity: torch.Tensor,
    log_weight: torch.Tensor,
    rng_context: RNGContext,
) -> torch.Tensor:
    """Systematic resampling directly to group counts, without ancestor states."""

    if multiplicity.shape != log_weight.shape or multiplicity.ndim != 1:
        raise ValueError("multiplicity and log_weight must be one-dimensional peers")
    population = int(multiplicity.sum().item())
    if population <= 0 or (multiplicity <= 0).any():
        raise ValueError("population must be positive")
    work = log_weight.double()
    masses = multiplicity.double() * torch.exp(work - work.max())
    cdf = torch.cumsum(masses / masses.sum(), dim=0)
    cdf[-1] = 1.0
    offset = counter_uniform(rng_context, 0, DrawKind.SYSTEMATIC_RESAMPLE)
    cumulative_counts = torch.floor(population * cdf - offset).long() + 1
    cumulative_counts.clamp_(0, population)
    counts = torch.diff(
        torch.cat(
            (
                torch.zeros(1, dtype=torch.long, device=log_weight.device),
                cumulative_counts,
            )
        )
    )
    if int(counts.sum().item()) != population or (counts < 0).any():
        raise RuntimeError("systematic resampling failed to preserve population")
    return counts.to(torch.int32)
