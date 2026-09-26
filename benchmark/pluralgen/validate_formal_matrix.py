from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.pluralgen.formal_experiment_matrix import (
    FORMAL_SEEDS,
    all_groups,
    validate_groups,
)
MDH_MAX_COUPLED_MISMATCH_RATE = 1e-3
MDH_BFLOAT16_MAX_COUPLED_MISMATCH_RATE = 1e-2
MDH_BFLOAT16_MAX_LOG_ERROR = 5e-3


def validate(state_path: Path, *, allow_incomplete: bool) -> dict:
    groups = all_groups()
    validate_groups(groups)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    failures = []
    incomplete = []
    statuses = Counter()
    if state.get("schema") != "pluralgen_formal_state_v1":
        failures.append("formal state schema is incompatible")
    expected_ids = {group.group_id for group in groups}
    retired = sorted(set(state.get("groups", {})) - expected_ids)

    for group in groups:
        record = state.get("groups", {}).get(group.group_id)
        status = record.get("status") if record else "missing"
        statuses[status] += 1
        if status != "completed":
            incomplete.append({"group_id": group.group_id, "status": status})
            if status in ("error", "failed", "timeout", "interrupted"):
                failures.append(f"{group.group_id}: terminal status {status}")
            continue
        artifact = Path(group.artifact)
        if not artifact.exists():
            failures.append(f"{group.group_id}: completed state has no artifact")
            continue
        try:
            _validate_artifact(group, json.loads(artifact.read_text(encoding="utf-8")))
        except (KeyError, TypeError, ValueError) as error:
            failures.append(f"{group.group_id}: {error}")

    passed = not failures and (allow_incomplete or not incomplete)
    return {
        "schema": "pluralgen_formal_validation_v1",
        "passed": passed,
        "allow_incomplete": allow_incomplete,
        "expected_groups": len(groups),
        "expected_configurations": sum(len(group.config_ids) for group in groups),
        "statuses": dict(statuses),
        "retired_state_group_count": len(retired),
        "retired_state_groups": retired,
        "incomplete_count": len(incomplete),
        "incomplete": incomplete,
        "failures": failures,
    }


def _validate_artifact(group, payload: dict) -> None:
    if payload.get("reproducibility") is None:
        raise ValueError("missing reproducibility metadata")
    if group.experiment in ("end_to_end", "ablation"):
        if payload.get("seeds") != list(FORMAL_SEEDS):
            raise ValueError("paired artifact seed schedule is incorrect")
        if payload.get("failures"):
            raise ValueError(f"paired prompt failures: {payload['failures']}")
        if len(payload.get("selected_examples", [])) != group.expected_prompts:
            raise ValueError("paired prompt inventory is incomplete")
        summary = payload.get("summary") or {}
        required = (
            "latency_speedup_geomean",
            "absolute_performance",
            "execution_trace",
            "resource_metrics",
            "semantic_metrics",
        )
        if any(summary.get(key) is None for key in required):
            raise ValueError("paired summary is missing formal metrics")
        density = summary["semantic_metrics"].get("density_head_ms", {})
        if density.get("num_available") != group.expected_prompts:
            raise ValueError("density-head timing is incomplete")
        profile = getattr(group, "validation_profile", None)
        if profile == "count_density":
            execution = summary.get("density_execution", {}).get("folded", {})
            if execution.get("num_available") != group.expected_prompts:
                raise ValueError("count-density execution trace is incomplete")
            logical_fraction = execution.get("backend_fraction", {}).get(
                "logical_gemm_density", 0.0
            )
            if payload.get("ablation") == "no_count_density_head":
                if logical_fraction != 1.0:
                    raise ValueError(
                        "count-density ablation did not expand every LM-head step"
                    )
                if execution.get("lm_head_expansion", 0.0) <= 1.0:
                    raise ValueError(
                        "count-density ablation did not increase LM-head rows"
                    )
            elif logical_fraction != 0.0:
                raise ValueError("full count-density reference used expanded LM head")
        if profile == "pluralgen_cuda_graph":
            replay = summary.get("semantic_metrics", {}).get(
                "cuda_graph_replay_fraction", {}
            )
            if replay.get("num_available") != group.expected_prompts:
                raise ValueError("CUDA-graph replay trace is incomplete")
            folded_fraction = replay.get("folded_mean")
            if payload.get("ablation") == "no_pluralgen_cuda_graph":
                if folded_fraction != 0.0:
                    raise ValueError("CUDA-graph ablation still replayed a graph")
            elif not isinstance(folded_fraction, (int, float)) or folded_fraction <= 0:
                raise ValueError("full reference did not replay a CUDA graph")
    elif group.experiment == "capacity":
        if payload.get("seeds") != list(FORMAL_SEEDS):
            raise ValueError("capacity artifact seed schedule is incorrect")
        points = payload.get("points", [])
        if len(points) != 1:
            raise ValueError("capacity group must contain exactly one point")
        for representation in ("explicit", "folded"):
            record = points[0].get("representations", {}).get(representation, {})
            if record.get("outcome") not in ("ok", "oom"):
                raise ValueError(f"capacity {representation} has invalid outcome")
            if (
                record["outcome"] == "ok"
                and record.get("num_prompts") != group.expected_prompts
            ):
                raise ValueError(
                    f"capacity {representation} prompt count is incomplete"
                )
    elif group.experiment == "serving":
        if payload.get("repeats") != len(FORMAL_SEEDS) or payload.get(
            "trace_seeds"
        ) != list(FORMAL_SEEDS):
            raise ValueError("serving trace seed schedule is incorrect")
        for representation in ("explicit", "folded"):
            runs = payload.get("runs", {}).get(representation, [])
            if len(runs) != len(FORMAL_SEEDS) or any(
                run.get("outcome") != "ok" for run in runs
            ):
                raise ValueError(f"serving {representation} traces are incomplete")
            required = (
                "requests_per_second",
                "logical_particle_tokens_per_second",
                "completion_latency_p50_ms",
                "completion_latency_p95_ms",
                "completion_latency_p99_ms",
                "admission_wait_p95_ms",
                "density_head_ms",
                "peak_kv_pages",
            )
            if any(any(run.get(key) is None for key in required) for run in runs):
                raise ValueError(f"serving {representation} metrics are incomplete")
    elif group.experiment == "mdh":
        results = payload.get("results", [])
        if len(results) != 90:
            raise ValueError("MDH grid is incomplete")
        required = (
            "lm_head_ms",
            "gemm_density_ms",
            "folded_mass_ms",
            "gemm_density_logical_draws_per_second",
            "folded_mass_logical_draws_per_second",
            "specialized_backend",
        )
        if any(any(result.get(key) is None for key in required) for result in results):
            raise ValueError("MDH extended metrics are incomplete")
        mismatch_rate_limit = (
            MDH_BFLOAT16_MAX_COUPLED_MISMATCH_RATE
            if payload.get("dtype") == "bfloat16"
            else MDH_MAX_COUPLED_MISMATCH_RATE
        )
        log_error_limit = (
            MDH_BFLOAT16_MAX_LOG_ERROR
            if payload.get("dtype") == "bfloat16"
            else 1e-4
        )
        for result in results:
            particles = result.get("particles")
            match_rate = result.get("coupled_token_match_rate")
            if not isinstance(particles, int) or particles <= 0:
                raise ValueError("MDH particle count is invalid")
            allowed_mismatches = max(
                1, math.floor(particles * mismatch_rate_limit)
            )
            minimum_match = 1.0 - allowed_mismatches / particles
            if (
                not isinstance(match_rate, (int, float))
                or not math.isfinite(match_rate)
                or match_rate < minimum_match
            ):
                raise ValueError(
                    "MDH coupled token match rate is too low: "
                    f"{match_rate} (minimum {minimum_match})"
                )
            for key in (
                "log_p_max_abs_error_on_matched_slots",
                "log_q_max_abs_error_on_matched_slots",
            ):
                value = result.get(key)
                if (
                    not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value > log_error_limit
                ):
                    raise ValueError(
                        f"MDH numerical error {key} is excessive: {value}"
                    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--state", default="artifacts/pluralgen/formal/formal_matrix_state.json"
    )
    parser.add_argument(
        "--output",
        default="artifacts/pluralgen/formal/formal_matrix_validation.json",
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    report = validate(Path(args.state), allow_incomplete=args.allow_incomplete)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "passed": report["passed"],
                "statuses": report["statuses"],
            }
        )
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
