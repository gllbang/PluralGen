from __future__ import annotations

from collections.abc import Sequence


def resolve_seeds(
    seed: int, repeats: int, seeds: Sequence[int] | None = None
) -> tuple[int, ...]:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    resolved = tuple(range(seed, seed + repeats)) if seeds is None else tuple(seeds)
    if len(resolved) != repeats:
        raise ValueError("the number of explicit seeds must equal repeats")
    if len(set(resolved)) != len(resolved):
        raise ValueError("explicit seeds must be unique")
    return resolved
