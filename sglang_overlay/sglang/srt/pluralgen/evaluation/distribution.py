from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2_contingency, norm


@dataclass(frozen=True)
class MultinomialComparison:
    total_variation: float
    chi_square: float
    chi_square_pvalue: float
    categories_original: int
    categories_tested: int
    collapsed_categories: int
    simultaneous_confidence_level: float
    simultaneous_difference_intervals: list[tuple[float, float]]
    max_simultaneous_abs_bound: float
    no_detectable_shift: bool
    equivalent_within_per_category_tolerance: bool


def _wilson_interval(count: int, total: int, z: float) -> tuple[float, float]:
    probability = count / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (probability + z2 / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            probability * (1.0 - probability) / total + z2 / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def compare_multinomial_counts(
    counts_a,
    counts_b,
    *,
    confidence_level: float = 0.95,
    min_pooled_count: int = 10,
    per_category_tolerance: float = 0.01,
) -> MultinomialComparison:
    """Compare two multinomial samples, collapsing sparse cells into one bin."""

    first = np.asarray(counts_a, dtype=np.int64)
    second = np.asarray(counts_b, dtype=np.int64)
    if first.ndim != 1 or second.ndim != 1 or first.shape != second.shape:
        raise ValueError("multinomial counts must be equal-length vectors")
    if np.any(first < 0) or np.any(second < 0):
        raise ValueError("multinomial counts cannot be negative")
    total_a = int(first.sum())
    total_b = int(second.sum())
    if total_a <= 0 or total_b <= 0:
        raise ValueError("multinomial samples cannot be empty")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")
    if min_pooled_count <= 0 or per_category_tolerance <= 0:
        raise ValueError("comparison thresholds must be positive")

    probability_a = first / total_a
    probability_b = second / total_b
    total_variation = float(0.5 * np.abs(probability_a - probability_b).sum())
    observed = (first + second) > 0
    categories_original = int(observed.sum())
    dense = (first + second) >= min_pooled_count
    collapsed_categories = int((observed & ~dense).sum())
    dense_first = first[dense]
    dense_second = second[dense]
    sparse_first = int(first[~dense].sum())
    sparse_second = int(second[~dense].sum())
    if sparse_first + sparse_second > 0:
        dense_first = np.append(dense_first, sparse_first)
        dense_second = np.append(dense_second, sparse_second)
    nonempty = (dense_first + dense_second) > 0
    dense_first = dense_first[nonempty]
    dense_second = dense_second[nonempty]
    if dense_first.size < 2:
        raise ValueError("multinomial comparison needs at least two observed bins")

    contingency = np.stack((dense_first, dense_second))
    chi_square, pvalue, _, _ = chi2_contingency(contingency, correction=False)
    categories_tested = int(dense_first.size)
    alpha = 1.0 - confidence_level
    # Two samples and K categories are covered jointly by a Bonferroni allocation.
    z = float(norm.ppf(1.0 - alpha / (4.0 * categories_tested)))
    intervals = []
    for count_a, count_b in zip(dense_first, dense_second, strict=True):
        lower_a, upper_a = _wilson_interval(int(count_a), total_a, z)
        lower_b, upper_b = _wilson_interval(int(count_b), total_b, z)
        intervals.append((lower_a - upper_b, upper_a - lower_b))
    max_bound = max(max(abs(lower), abs(upper)) for lower, upper in intervals)
    return MultinomialComparison(
        total_variation=total_variation,
        chi_square=float(chi_square),
        chi_square_pvalue=float(pvalue),
        categories_original=categories_original,
        categories_tested=categories_tested,
        collapsed_categories=collapsed_categories,
        simultaneous_confidence_level=confidence_level,
        simultaneous_difference_intervals=intervals,
        max_simultaneous_abs_bound=max_bound,
        no_detectable_shift=bool(pvalue >= alpha),
        equivalent_within_per_category_tolerance=bool(
            all(
                lower >= -per_category_tolerance and upper <= per_category_tolerance
                for lower, upper in intervals
            )
        ),
    )
