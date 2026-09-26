from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Any

from sglang.srt.pluralgen.density_plan.shape_table import ShapeTable

DEFAULT_SLO_FACTORS = (0.75, 1.0, 1.25, 1.5, 2.0)


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values or not 0.0 <= quantile <= 1.0:
        raise ValueError("percentile requires values and a valid quantile")
    ordered = sorted(float(value) for value in values)
    position = quantile * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def explicit_reference_p95(
    payload: dict[str, Any], *, reference_concurrency: int
) -> float:
    if reference_concurrency <= 0:
        raise ValueError("SLO reference concurrency must be positive")
    if payload.get("concurrency") != reference_concurrency:
        raise ValueError(
            "SLO reference must be a "
            f"concurrency-{reference_concurrency} artifact"
        )
    runs = payload.get("runs", {}).get("explicit", [])
    if not runs or any(run.get("outcome", "ok") != "ok" for run in runs):
        raise ValueError("SLO reference explicit baseline did not complete")
    records = [
        record
        for run in runs
        for record in run["records"]
        if record["measured"]
    ]
    return percentile(
        [record["completion_latency_ms"] for record in records], 0.95
    )


def explicit_single_request_p95(payload: dict[str, Any]) -> float:
    return explicit_reference_p95(payload, reference_concurrency=1)


def validate_slo_compatibility(
    reference: dict[str, Any], payload: dict[str, Any]
) -> None:
    fields = (
        "model",
        "algorithm",
        "dataset",
        "particles_per_request",
        "horizon",
        "shape_table",
    )
    mismatches = [
        field
        for field in fields
        if _compatibility_value(reference, field)
        != _compatibility_value(payload, field)
    ]
    if mismatches:
        raise ValueError(
            "SLO artifacts have incompatible fields: " + ", ".join(mismatches)
        )


def _compatibility_value(payload: dict[str, Any], field: str) -> Any:
    if field == "shape_table":
        return payload.get(field) or ShapeTable().to_dict()
    return payload.get(field)


def goodput_curve(
    payload: dict[str, Any],
    reference_p95_ms: float,
    factors: Sequence[float] = DEFAULT_SLO_FACTORS,
) -> dict[str, list[dict[str, Any]]]:
    if reference_p95_ms <= 0 or any(factor <= 0 for factor in factors):
        raise ValueError("SLO reference and factors must be positive")
    result = {}
    for representation in ("explicit", "folded"):
        points = []
        runs = payload["runs"][representation]
        for factor in factors:
            deadline_ms = reference_p95_ms * factor
            run_goodputs = []
            run_ontime_rates = []
            for run in runs:
                if run.get("outcome", "ok") != "ok":
                    run_goodputs.append(0.0)
                    run_ontime_rates.append(0.0)
                    continue
                measured = [
                    record for record in run["records"] if record["measured"]
                ]
                if not measured or run["duration_seconds"] <= 0:
                    raise ValueError("SLO run has no measured requests or duration")
                ontime = sum(
                    record["completion_latency_ms"] <= deadline_ms
                    for record in measured
                )
                run_goodputs.append(ontime / run["duration_seconds"])
                run_ontime_rates.append(ontime / len(measured))
            points.append(
                {
                    "deadline_factor": float(factor),
                    "deadline_ms": deadline_ms,
                    "median_goodput_requests_per_second": statistics.median(
                        run_goodputs
                    ),
                    "median_ontime_rate": statistics.median(run_ontime_rates),
                    "run_goodput_requests_per_second": run_goodputs,
                    "run_ontime_rate": run_ontime_rates,
                }
            )
        result[representation] = points
    return result
