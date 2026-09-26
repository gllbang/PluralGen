from __future__ import annotations

import copy
import random
import statistics
from collections.abc import Callable, Sequence
from typing import Any

from sglang.srt.pluralgen.density_plan.shape_table import ShapeTable
from sglang.srt.pluralgen.evaluation.slo import percentile

IDENTITY_FIELDS = (
    "scope",
    "model",
    "algorithm",
    "algorithm_config",
    "shape_table",
    "dataset",
    "particles_per_request",
    "concurrency",
    "horizon",
    "warmup_requests",
    "warmup_horizon",
    "min_completed_requests",
    "min_duration_seconds",
    "gpu",
    "torch",
    "cuda",
)


class ClosedLoopValidationError(ValueError):
    def __init__(self, message: str, report: dict[str, Any]):
        super().__init__(message)
        self.report = report


def max_completion_gap_ms(run: dict[str, Any]) -> float:
    completion_times = sorted(
        float(record["completion_time_since_phase_start_ms"])
        for record in run["records"]
        if record["measured"]
    )
    if not completion_times:
        raise ValueError("closed-loop run has no measured completion records")
    return max(
        current - previous
        for previous, current in zip(
            [0.0, *completion_times[:-1]], completion_times, strict=True
        )
    )


def matched_completion_latency_metrics(
    explicit: dict[str, Any], folded: dict[str, Any]
) -> dict[str, Any]:
    """Compare latency on request IDs completed by both representations."""

    def measured_latencies(run: dict[str, Any]) -> dict[int, float]:
        result = {}
        for record in run.get("records", []):
            if not record.get("measured", False):
                continue
            if "request_id" not in record or "completion_latency_ms" not in record:
                raise ValueError(
                    "matched latency requires request_id and completion_latency_ms"
                )
            request_id = int(record["request_id"])
            if request_id in result:
                raise ValueError(f"duplicate measured request_id: {request_id}")
            result[request_id] = float(record["completion_latency_ms"])
        return result

    explicit_by_id = measured_latencies(explicit)
    folded_by_id = measured_latencies(folded)
    matched_ids = explicit_by_id.keys() & folded_by_id.keys()
    if not matched_ids:
        raise ValueError("explicit and folded runs have no matched measured requests")
    explicit_latencies = [explicit_by_id[request_id] for request_id in matched_ids]
    folded_latencies = [folded_by_id[request_id] for request_id in matched_ids]
    metrics: dict[str, Any] = {
        "matched_requests": len(matched_ids),
        "explicit_measured_requests": len(explicit_by_id),
        "folded_measured_requests": len(folded_by_id),
    }
    for name, quantile in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
        explicit_value = percentile(explicit_latencies, quantile)
        folded_value = percentile(folded_latencies, quantile)
        metrics[f"explicit_{name}_ms"] = explicit_value
        metrics[f"folded_{name}_ms"] = folded_value
        metrics[f"{name}_latency_speedup"] = explicit_value / folded_value
    return metrics


def validate_closed_loop_compatibility(
    reference: dict[str, Any], payload: dict[str, Any]
) -> None:
    mismatches = [
        field
        for field in IDENTITY_FIELDS
        if _identity_value(reference, field) != _identity_value(payload, field)
    ]
    if mismatches:
        raise ValueError(
            "closed-loop artifacts have incompatible fields: " + ", ".join(mismatches)
        )


def _identity_value(payload: dict[str, Any], field: str) -> Any:
    if field == "shape_table":
        return payload.get(field) or ShapeTable().to_dict()
    return payload.get(field)


def summarize_closed_loop_artifacts(
    artifacts: Sequence[tuple[str, dict[str, Any]]],
    *,
    bootstrap_samples: int = 10_000,
    bootstrap_seed: int = 0,
    max_gap_to_p50: float = 3.0,
) -> dict[str, Any]:
    """Validate, deduplicate, and summarize seed-paired closed-loop traces."""

    if not artifacts:
        raise ValueError("at least one closed-loop artifact is required")
    if bootstrap_samples <= 0 or max_gap_to_p50 <= 0:
        raise ValueError("bootstrap samples and max gap ratio must be positive")

    reference = artifacts[0][1]
    candidates: dict[int, list[dict[str, Any]]] = {}
    for path, payload in artifacts:
        validate_closed_loop_compatibility(reference, payload)
        traces = _artifact_traces(path, payload, max_gap_to_p50=max_gap_to_p50)
        for trace in traces:
            candidates.setdefault(trace["trace_seed"], []).append(trace)

    selected = []
    excluded = []
    for trace_seed, traces in sorted(candidates.items()):
        accepted = [trace for trace in traces if trace["accepted"]]
        rejected = [trace for trace in traces if not trace["accepted"]]
        if len(accepted) > 1:
            paths = [trace["artifact"] for trace in accepted]
            raise ValueError(
                f"trace seed {trace_seed} has multiple accepted candidates: {paths}"
            )
        if accepted:
            selected.append(accepted[0])
            excluded.extend(rejected)
        else:
            excluded.extend(rejected)

    validation = {
        "max_completion_gap_to_p50": max_gap_to_p50,
        "accepted_trace_seeds": [trace["trace_seed"] for trace in selected],
        "excluded_traces": [_trace_diagnostic(trace) for trace in excluded],
    }
    if not selected:
        raise ClosedLoopValidationError(
            "no closed-loop trace pairs passed validation",
            {
                "scope": "validated_closed_loop_seed_summary",
                "validation": validation,
                "summary": None,
                "merged_artifact": None,
            },
        )

    rows = [_paired_metrics(trace) for trace in selected]
    summary = _summarize_rows(
        rows, bootstrap_samples=bootstrap_samples, seed=bootstrap_seed
    )
    merged = _merged_payload(reference, selected, summary)
    return {
        "scope": "validated_closed_loop_seed_summary",
        "validation": validation,
        "summary": summary,
        "merged_artifact": merged,
    }


def _artifact_traces(
    path: str, payload: dict[str, Any], *, max_gap_to_p50: float
) -> list[dict[str, Any]]:
    seeds = payload.get("trace_seeds", [])
    orders = payload.get("measurement_orders", [])
    explicit_runs = payload.get("runs", {}).get("explicit", [])
    folded_runs = payload.get("runs", {}).get("folded", [])
    lengths = {len(seeds), len(orders), len(explicit_runs), len(folded_runs)}
    if len(lengths) != 1:
        raise ValueError(f"artifact {path} has inconsistent paired trace counts")

    traces = []
    for index, (seed, order, explicit, folded) in enumerate(
        zip(seeds, orders, explicit_runs, folded_runs, strict=True)
    ):
        diagnostics = {
            representation: _validate_run(
                run,
                payload,
                max_gap_to_p50=max_gap_to_p50,
            )
            for representation, run in (("explicit", explicit), ("folded", folded))
        }
        traces.append(
            {
                "artifact": path,
                "artifact_trace_index": index,
                "trace_seed": int(seed),
                "measurement_order": list(order),
                "explicit": explicit,
                "folded": folded,
                "diagnostics": diagnostics,
                "accepted": all(
                    diagnostic["accepted"] for diagnostic in diagnostics.values()
                ),
            }
        )
    return traces


def _validate_run(
    run: dict[str, Any],
    payload: dict[str, Any],
    *,
    max_gap_to_p50: float,
) -> dict[str, Any]:
    measured_count = sum(record["measured"] for record in run.get("records", []))
    gap_ms = max_completion_gap_ms(run)
    p50_ms = float(run["completion_latency_p50_ms"])
    reasons = []
    if run["duration_seconds"] < payload["min_duration_seconds"]:
        reasons.append("measurement_duration_below_minimum")
    if run["completed_requests"] < payload["min_completed_requests"]:
        reasons.append("completed_requests_below_minimum")
    if measured_count != run["completed_requests"]:
        reasons.append("measured_record_count_mismatch")
    if gap_ms > max_gap_to_p50 * p50_ms:
        reasons.append("completion_gap_exceeds_p50_multiple")
    return {
        "accepted": not reasons,
        "reasons": reasons,
        "duration_seconds": run["duration_seconds"],
        "completed_requests": run["completed_requests"],
        "measured_records": measured_count,
        "completion_latency_p50_ms": p50_ms,
        "max_completion_gap_ms": gap_ms,
        "max_completion_gap_to_p50": gap_ms / p50_ms,
    }


def _paired_metrics(trace: dict[str, Any]) -> dict[str, Any]:
    explicit = trace["explicit"]
    folded = trace["folded"]
    matched_latency = matched_completion_latency_metrics(explicit, folded)
    row = {
        "trace_seed": trace["trace_seed"],
        "artifact": trace["artifact"],
        "artifact_trace_index": trace["artifact_trace_index"],
        "measurement_order": trace["measurement_order"],
        "explicit_requests_per_second": explicit["requests_per_second"],
        "folded_requests_per_second": folded["requests_per_second"],
        "throughput_speedup": folded["requests_per_second"]
        / explicit["requests_per_second"],
        "p95_latency_speedup": matched_latency["p95_latency_speedup"],
        "p99_latency_speedup": matched_latency["p99_latency_speedup"],
        "matched_latency": matched_latency,
        "raw_p95_latency_speedup": explicit["completion_latency_p95_ms"]
        / folded["completion_latency_p95_ms"],
        "raw_p99_latency_speedup": explicit["completion_latency_p99_ms"]
        / folded["completion_latency_p99_ms"],
        "peak_kv_ratio": folded["peak_kv_pages"] / explicit["peak_kv_pages"],
        "transformer_row_ratio": folded["physical_transformer_rows"]
        / explicit["physical_transformer_rows"],
        "lm_head_row_ratio": folded["physical_lm_head_rows"]
        / explicit["physical_lm_head_rows"],
        "explicit_max_completion_gap_ms": trace["diagnostics"]["explicit"][
            "max_completion_gap_ms"
        ],
        "folded_max_completion_gap_ms": trace["diagnostics"]["folded"][
            "max_completion_gap_ms"
        ],
    }
    for metric in (
        "requests_per_second",
        "logical_particle_tokens_per_second",
        "completion_latency_mean_ms",
        "completion_latency_p50_ms",
        "completion_latency_p95_ms",
        "completion_latency_p99_ms",
        "admission_wait_mean_ms",
        "admission_wait_p95_ms",
        "nvml_process_peak_bytes",
        "torch_peak_allocated_bytes",
        "density_head_ms",
    ):
        row[f"explicit_{metric}"] = explicit.get(metric)
        row[f"folded_{metric}"] = folded.get(metric)
    return row


def _summarize_rows(
    rows: Sequence[dict[str, Any]], *, bootstrap_samples: int, seed: int
) -> dict[str, Any]:
    metrics = (
        "throughput_speedup",
        "p95_latency_speedup",
        "p99_latency_speedup",
        "peak_kv_ratio",
        "transformer_row_ratio",
        "lm_head_row_ratio",
    )
    summary: dict[str, Any] = {
        "num_trace_pairs": len(rows),
        "trace_seeds": [row["trace_seed"] for row in rows],
        "per_trace": list(rows),
    }
    for offset, metric in enumerate(metrics):
        statistic = lambda sample, key=metric: statistics.median(
            row[key] for row in sample
        )
        summary[f"median_{metric}"] = statistic(rows)
        summary[f"median_{metric}_ci95"] = _bootstrap_ci(
            rows,
            statistic,
            samples=bootstrap_samples,
            seed=seed + offset,
        )
    summary.update(
        {
            "ratio_of_median_throughputs": statistics.median(
                row["folded_requests_per_second"] for row in rows
            )
            / statistics.median(row["explicit_requests_per_second"] for row in rows),
            "median_peak_kv_reduction": 1.0 - summary["median_peak_kv_ratio"],
            "median_transformer_row_reduction": 1.0
            - summary["median_transformer_row_ratio"],
            "median_lm_head_row_reduction": 1.0 - summary["median_lm_head_row_ratio"],
        }
    )
    summary["absolute_metrics"] = _summarize_absolute_metrics(rows)
    return summary


def _summarize_absolute_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    metrics = (
        "requests_per_second",
        "logical_particle_tokens_per_second",
        "completion_latency_mean_ms",
        "completion_latency_p50_ms",
        "completion_latency_p95_ms",
        "completion_latency_p99_ms",
        "admission_wait_mean_ms",
        "admission_wait_p95_ms",
        "nvml_process_peak_bytes",
        "torch_peak_allocated_bytes",
        "density_head_ms",
    )
    result = {}
    for metric in metrics:
        entry = {"num_trace_pairs": len(rows)}
        for representation in ("explicit", "folded"):
            values = [
                row[f"{representation}_{metric}"]
                for row in rows
                if row[f"{representation}_{metric}"] is not None
            ]
            entry[f"{representation}_num_available"] = len(values)
            entry[f"{representation}_median"] = (
                statistics.median(values) if values else None
            )
        result[metric] = entry
    return result


def _bootstrap_ci(
    rows: Sequence[dict[str, Any]],
    statistic: Callable[[Sequence[dict[str, Any]]], float],
    *,
    samples: int,
    seed: int,
) -> list[float]:
    generator = random.Random(seed)
    estimates = [
        statistic([rows[generator.randrange(len(rows))] for _ in rows])
        for _ in range(samples)
    ]
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]


def _merged_payload(
    reference: dict[str, Any],
    selected: Sequence[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    payload = copy.deepcopy(reference)
    payload.update(
        {
            "scope": reference["scope"],
            "command": "validated merge; see source_artifacts",
            "source_artifacts": sorted({trace["artifact"] for trace in selected}),
            "repeats": len(selected),
            "trace_seeds": [trace["trace_seed"] for trace in selected],
            "measurement_orders": [trace["measurement_order"] for trace in selected],
            "runs": {
                representation: [trace[representation] for trace in selected]
                for representation in ("explicit", "folded")
            },
        }
    )
    payload["explicit_median_requests_per_second"] = statistics.median(
        run["requests_per_second"] for run in payload["runs"]["explicit"]
    )
    payload["folded_median_requests_per_second"] = statistics.median(
        run["requests_per_second"] for run in payload["runs"]["folded"]
    )
    payload["throughput_speedup"] = summary["ratio_of_median_throughputs"]
    return payload


def _trace_diagnostic(trace: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact": trace["artifact"],
        "artifact_trace_index": trace["artifact_trace_index"],
        "trace_seed": trace["trace_seed"],
        "diagnostics": trace["diagnostics"],
    }
