from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from collections.abc import Callable, Sequence


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot compute a quantile of an empty sample")
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _geometric_mean(values: Sequence[float]) -> float:
    if not values or any(value <= 0 or not math.isfinite(value) for value in values):
        raise ValueError("geometric mean requires finite positive values")
    return math.exp(statistics.mean(math.log(value) for value in values))


def _nonnegative_geometric_mean(values: Sequence[float]) -> float:
    if not values or any(value < 0 or not math.isfinite(value) for value in values):
        raise ValueError("geometric mean requires finite nonnegative values")
    if any(value == 0 for value in values):
        return 0.0
    return _geometric_mean(values)


def _bootstrap_ci(
    rows: Sequence[dict],
    statistic: Callable[[Sequence[dict]], float],
    *,
    samples: int,
    seed: int,
) -> list[float]:
    if samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    generator = random.Random(seed)
    estimates = []
    for _ in range(samples):
        sample = [rows[generator.randrange(len(rows))] for _ in rows]
        estimates.append(statistic(sample))
    return [_quantile(estimates, 0.025), _quantile(estimates, 0.975)]


def summarize_paired_artifacts(
    payloads: Sequence[dict], *, bootstrap_samples: int = 10_000, seed: int = 0
) -> dict:
    """Summarize complete paired prompt artifacts without dropping failures."""

    if not payloads:
        raise ValueError("at least one paired artifact is required")
    rows = []
    revisions = set()
    for payload in payloads:
        required = (
            "example_id",
            "explicit_median_ms",
            "folded_median_ms",
            "explicit_accuracy",
            "folded_accuracy",
            "explicit_parsed_rate",
            "folded_parsed_rate",
            "evaluator_revision",
            "runs",
        )
        missing = [key for key in required if payload.get(key) is None]
        if missing:
            raise ValueError(
                f"paired artifact for {payload.get('example_id')} is incomplete: {missing}"
            )
        explicit_peaks = [run["peak_kv_pages"] for run in payload["runs"]["explicit"]]
        folded_peaks = [run["peak_kv_pages"] for run in payload["runs"]["folded"]]
        explicit_rows = [
            run["physical_transformer_rows"] for run in payload["runs"]["explicit"]
        ]
        folded_rows = [
            run["physical_transformer_rows"] for run in payload["runs"]["folded"]
        ]
        explicit_lm_head_rows = [
            run["physical_lm_head_rows"] for run in payload["runs"]["explicit"]
        ]
        folded_lm_head_rows = [
            run["physical_lm_head_rows"] for run in payload["runs"]["folded"]
        ]
        row = {
            "example_id": payload["example_id"],
            "particles": payload.get("particles"),
            "explicit_median_ms": payload["explicit_median_ms"],
            "folded_median_ms": payload["folded_median_ms"],
            "latency_ratio": payload["explicit_median_ms"]
            / payload["folded_median_ms"],
            "kv_ratio": statistics.median(folded_peaks)
            / statistics.median(explicit_peaks),
            "transformer_row_ratio": statistics.median(folded_rows)
            / statistics.median(explicit_rows),
            "lm_head_row_ratio": statistics.median(folded_lm_head_rows)
            / statistics.median(explicit_lm_head_rows),
            "explicit_accuracy": payload["explicit_accuracy"],
            "folded_accuracy": payload["folded_accuracy"],
            "explicit_parsed_rate": payload["explicit_parsed_rate"],
            "folded_parsed_rate": payload["folded_parsed_rate"],
            "semantic": _paired_semantic_metrics(payload),
            "execution_trace": _paired_execution_trace(payload),
            "density_execution": _paired_density_execution(payload),
        }
        for metric in (
            "torch_peak_allocated_bytes",
            "torch_peak_allocated_delta_bytes",
            "torch_peak_reserved_bytes",
            "torch_peak_reserved_delta_bytes",
            "nvml_process_peak_bytes",
            "nvml_process_peak_delta_bytes",
        ):
            explicit_values = [run.get(metric) for run in payload["runs"]["explicit"]]
            folded_values = [run.get(metric) for run in payload["runs"]["folded"]]
            metric_available = (
                all(value is not None for value in explicit_values + folded_values)
                and statistics.median(explicit_values) > 0
            )
            row[f"{metric}_ratio"] = (
                statistics.median(folded_values) / statistics.median(explicit_values)
                if metric_available
                else None
            )
        rows.append(row)
        revisions.add(payload["evaluator_revision"])
    if len(revisions) != 1:
        raise ValueError(f"mixed evaluator revisions: {sorted(revisions)}")

    speedup = lambda sample: _geometric_mean([row["latency_ratio"] for row in sample])
    kv_ratio = lambda sample: _geometric_mean([row["kv_ratio"] for row in sample])
    transformer_ratio = lambda sample: _geometric_mean(
        [row["transformer_row_ratio"] for row in sample]
    )
    lm_head_ratio = lambda sample: _geometric_mean(
        [row["lm_head_row_ratio"] for row in sample]
    )
    accuracy_delta = lambda sample: statistics.mean(
        row["folded_accuracy"] - row["explicit_accuracy"] for row in sample
    )
    parsed_delta = lambda sample: statistics.mean(
        row["folded_parsed_rate"] - row["explicit_parsed_rate"] for row in sample
    )
    summary = {
        "num_examples": len(rows),
        "evaluator_revision": revisions.pop(),
        "latency_speedup_geomean": speedup(rows),
        "latency_speedup_ci95": _bootstrap_ci(
            rows, speedup, samples=bootstrap_samples, seed=seed
        ),
        "peak_kv_reduction_geomean": 1.0 - kv_ratio(rows),
        "peak_kv_ratio_ci95": _bootstrap_ci(
            rows, kv_ratio, samples=bootstrap_samples, seed=seed + 1
        ),
        "transformer_row_reduction_geomean": 1.0 - transformer_ratio(rows),
        "transformer_row_ratio_ci95": _bootstrap_ci(
            rows, transformer_ratio, samples=bootstrap_samples, seed=seed + 2
        ),
        "lm_head_row_reduction_geomean": 1.0 - lm_head_ratio(rows),
        "lm_head_row_ratio_ci95": _bootstrap_ci(
            rows, lm_head_ratio, samples=bootstrap_samples, seed=seed + 3
        ),
        "explicit_accuracy": statistics.mean(row["explicit_accuracy"] for row in rows),
        "folded_accuracy": statistics.mean(row["folded_accuracy"] for row in rows),
        "accuracy_delta": accuracy_delta(rows),
        "accuracy_delta_ci95": _bootstrap_ci(
            rows, accuracy_delta, samples=bootstrap_samples, seed=seed + 4
        ),
        "explicit_parsed_rate": statistics.mean(
            row["explicit_parsed_rate"] for row in rows
        ),
        "folded_parsed_rate": statistics.mean(
            row["folded_parsed_rate"] for row in rows
        ),
        "parsed_rate_delta": parsed_delta(rows),
        "parsed_rate_delta_ci95": _bootstrap_ci(
            rows, parsed_delta, samples=bootstrap_samples, seed=seed + 5
        ),
        "per_example": rows,
    }
    summary["absolute_performance"] = _summarize_absolute_performance(rows)
    summary["execution_trace"] = _summarize_execution_trace(rows)
    summary["density_execution"] = _summarize_density_execution(rows)
    summary["resource_metrics"] = _summarize_resource_metrics(
        rows, bootstrap_samples=bootstrap_samples, seed=seed + 10
    )
    summary["semantic_metrics"] = _summarize_semantic_metrics(
        rows, bootstrap_samples=bootstrap_samples, seed=seed + 20
    )
    return summary


def _summarize_absolute_performance(rows: Sequence[dict]) -> dict:
    result = {}
    for representation in ("explicit", "folded"):
        latencies = [row[f"{representation}_median_ms"] for row in rows]
        logical_tokens_per_second = []
        for row in rows:
            generated_tokens = row["semantic"]["generated_tokens"]
            particles = row["particles"]
            if generated_tokens is None or particles is None:
                continue
            logical_tokens_per_second.append(
                particles
                * generated_tokens[representation]
                * 1000.0
                / row[f"{representation}_median_ms"]
            )
        result[representation] = {
            "completion_latency_mean_ms": statistics.mean(latencies),
            "completion_latency_p50_ms": _quantile(latencies, 0.50),
            "completion_latency_p95_ms": _quantile(latencies, 0.95),
            "completion_latency_p99_ms": _quantile(latencies, 0.99),
            "logical_particle_tokens_per_second_mean": (
                statistics.mean(logical_tokens_per_second)
                if logical_tokens_per_second
                else None
            ),
            "logical_particle_tokens_per_second_geomean": (
                _geometric_mean(logical_tokens_per_second)
                if logical_tokens_per_second
                else None
            ),
        }
    return result


def _paired_execution_trace(payload: dict) -> dict[str, dict[str, float] | None]:
    particles = payload.get("particles")
    if not isinstance(particles, int) or particles <= 0:
        return {name: None for name in ("u_over_n", "k_over_n")}
    result = {}
    for metric, trace_key in (("u_over_n", "unique_rows"), ("k_over_n", "kv_pages")):
        values = {}
        try:
            for representation in ("explicit", "folded"):
                per_run = [
                    statistics.mean(
                        item[trace_key] / particles for item in run["trace"]
                    )
                    for run in payload["runs"][representation]
                    if run["trace"]
                ]
                if not per_run:
                    raise ValueError
                values[representation] = statistics.median(per_run)
        except (KeyError, TypeError, ValueError):
            result[metric] = None
        else:
            result[metric] = values
    return result


def _summarize_execution_trace(rows: Sequence[dict]) -> dict:
    result = {}
    for metric in ("u_over_n", "k_over_n"):
        available = [row for row in rows if row["execution_trace"][metric] is not None]
        result[metric] = {
            "num_available": len(available),
            "num_examples": len(rows),
            "explicit_mean": (
                statistics.mean(
                    row["execution_trace"][metric]["explicit"] for row in available
                )
                if available
                else None
            ),
            "folded_mean": (
                statistics.mean(
                    row["execution_trace"][metric]["folded"] for row in available
                )
                if available
                else None
            ),
        }
    return result


def _paired_density_execution(payload: dict) -> dict[str, dict | None]:
    result = {}
    for representation in ("explicit", "folded"):
        backend_counts = Counter()
        physical_rows = Counter()
        logical_rows = Counter()
        lm_head_rows = Counter()
        try:
            runs = payload["runs"][representation]
            if not runs:
                raise ValueError
            for run in runs:
                backend_counts.update(run["density_backend_counts"])
                physical_rows.update(run["density_physical_rows_by_backend"])
                logical_rows.update(run["density_logical_rows_by_backend"])
                lm_head_rows.update(run["lm_head_rows_by_backend"])
            if not backend_counts or sum(physical_rows.values()) <= 0:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            result[representation] = None
            continue
        invocations = sum(backend_counts.values())
        result[representation] = {
            "backend_invocations": dict(backend_counts),
            "backend_fraction": {
                backend: count / invocations
                for backend, count in sorted(backend_counts.items())
            },
            "physical_rows_by_backend": dict(physical_rows),
            "logical_rows_by_backend": dict(logical_rows),
            "lm_head_rows_by_backend": dict(lm_head_rows),
            "physical_rows": sum(physical_rows.values()),
            "logical_rows": sum(logical_rows.values()),
            "lm_head_rows": sum(lm_head_rows.values()),
            "lm_head_expansion": (
                sum(lm_head_rows.values()) / sum(physical_rows.values())
            ),
        }
    return result


def _summarize_density_execution(rows: Sequence[dict]) -> dict:
    result = {"num_examples": len(rows)}
    for representation in ("explicit", "folded"):
        available = [
            row["density_execution"][representation]
            for row in rows
            if row["density_execution"][representation] is not None
        ]
        if not available:
            result[representation] = {"num_available": 0}
            continue
        backend_counts = Counter()
        physical_rows = Counter()
        logical_rows = Counter()
        lm_head_rows = Counter()
        for record in available:
            backend_counts.update(record["backend_invocations"])
            physical_rows.update(record["physical_rows_by_backend"])
            logical_rows.update(record["logical_rows_by_backend"])
            lm_head_rows.update(record["lm_head_rows_by_backend"])
        invocations = sum(backend_counts.values())
        physical_total = sum(physical_rows.values())
        result[representation] = {
            "num_available": len(available),
            "backend_invocations": dict(backend_counts),
            "backend_fraction": {
                backend: count / invocations
                for backend, count in sorted(backend_counts.items())
            },
            "physical_rows_by_backend": dict(physical_rows),
            "logical_rows_by_backend": dict(logical_rows),
            "lm_head_rows_by_backend": dict(lm_head_rows),
            "physical_rows": physical_total,
            "logical_rows": sum(logical_rows.values()),
            "lm_head_rows": sum(lm_head_rows.values()),
            "lm_head_expansion": sum(lm_head_rows.values()) / physical_total,
        }
    return result


def _paired_semantic_metrics(payload: dict) -> dict[str, dict[str, float] | None]:
    particles = payload.get("particles")
    result = {}
    extractors = {
        "generated_tokens": lambda run: float(len(run["final_token_ids"])),
        "steps": lambda run: float(run["steps"]),
        "resamples_per_100_steps": lambda run: (
            100.0 * float(run["resample_count"]) / float(run["steps"])
        ),
        "density_head_ms": lambda run: float(run["density_head_ms"]),
        "cuda_graph_replay_fraction": lambda run: (
            float(run["cuda_graph_replay_steps"]) / float(run["steps"])
        ),
        "final_selected_group_mass": lambda run: float(
            run["final_selected_group_mass"]
        ),
        "terminal_ess_fraction": lambda run: (
            float(run["trace"][-1]["ess"]) / float(particles)
        ),
    }
    for metric, extract in extractors.items():
        try:
            explicit = [extract(run) for run in payload["runs"]["explicit"]]
            folded = [extract(run) for run in payload["runs"]["folded"]]
            values = explicit + folded
            if not values or any(not math.isfinite(value) for value in values):
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
            result[metric] = None
            continue
        result[metric] = {
            "explicit": statistics.median(explicit),
            "folded": statistics.median(folded),
        }
    matches = payload.get("coupled_trajectory_matches")
    result["coupled_trajectory_match_rate"] = (
        {
            "explicit": 1.0,
            "folded": statistics.mean(bool(value) for value in matches),
        }
        if isinstance(matches, list) and matches
        else None
    )
    return result


def _summarize_semantic_metrics(
    rows: Sequence[dict], *, bootstrap_samples: int, seed: int
) -> dict:
    metric_names = (
        "generated_tokens",
        "steps",
        "resamples_per_100_steps",
        "final_selected_group_mass",
        "terminal_ess_fraction",
        "coupled_trajectory_match_rate",
        "density_head_ms",
        "cuda_graph_replay_fraction",
    )
    result = {}
    for offset, metric in enumerate(metric_names):
        available = [row for row in rows if row["semantic"][metric] is not None]
        entry = {
            "num_available": len(available),
            "num_examples": len(rows),
            "explicit_mean": None,
            "folded_mean": None,
            "folded_minus_explicit": None,
            "folded_minus_explicit_ci95": None,
        }
        if available:
            explicit_mean = statistics.mean(
                row["semantic"][metric]["explicit"] for row in available
            )
            folded_mean = statistics.mean(
                row["semantic"][metric]["folded"] for row in available
            )
            delta = lambda sample, name=metric: statistics.mean(
                row["semantic"][name]["folded"] - row["semantic"][name]["explicit"]
                for row in sample
            )
            entry.update(
                {
                    "explicit_mean": explicit_mean,
                    "folded_mean": folded_mean,
                    "folded_minus_explicit": folded_mean - explicit_mean,
                    "folded_minus_explicit_ci95": _bootstrap_ci(
                        available,
                        delta,
                        samples=bootstrap_samples,
                        seed=seed + offset,
                    ),
                }
            )
        result[metric] = entry
    return result


def _summarize_resource_metrics(
    rows: Sequence[dict], *, bootstrap_samples: int, seed: int
) -> dict:
    result = {}
    metrics = (
        "torch_peak_allocated_bytes",
        "torch_peak_allocated_delta_bytes",
        "torch_peak_reserved_bytes",
        "torch_peak_reserved_delta_bytes",
        "nvml_process_peak_bytes",
        "nvml_process_peak_delta_bytes",
    )
    for offset, metric in enumerate(metrics):
        ratio_key = f"{metric}_ratio"
        available = [row for row in rows if row[ratio_key] is not None]
        entry = {
            "num_available": len(available),
            "num_examples": len(rows),
            "folded_to_explicit_ratio_geomean": None,
            "folded_to_explicit_ratio_ci95": None,
            "reduction_geomean": None,
        }
        if available:
            statistic = lambda sample, key=ratio_key: _nonnegative_geometric_mean(
                [row[key] for row in sample]
            )
            ratio = statistic(available)
            entry.update(
                {
                    "folded_to_explicit_ratio_geomean": ratio,
                    "folded_to_explicit_ratio_ci95": _bootstrap_ci(
                        available,
                        statistic,
                        samples=bootstrap_samples,
                        seed=seed + offset,
                    ),
                    "reduction_geomean": 1.0 - ratio,
                }
            )
        result[metric] = entry
    return result
