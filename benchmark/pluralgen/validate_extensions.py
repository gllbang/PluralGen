"""Validate extension artifacts without changing or comparing formal artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.pluralgen.extended_experiment_matrix import (
    compression_groups,
    dynamic_serving_groups,
    fixed_serving_groups,
    length_groups,
)
from benchmark.pluralgen.formal_experiment_matrix import FORMAL_SEEDS, MODELS
from benchmark.pluralgen.anonymity import portable_path

SLO_FACTORS = (0.75, 1.0, 1.25, 1.5, 2.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/pluralgen/extensions")
    args = parser.parse_args()
    families = {"compression": compression_groups(), "context": length_groups(), "serving_fixed": fixed_serving_groups(), "dynamic": dynamic_serving_groups()}
    report = {"schema": "pluralgen_extension_validation_v1", "families": {}, "failures": []}
    for name, groups in families.items():
        root = Path(args.root) / name
        complete = 0
        for group in groups:
            path = root / f"{group.group_id}.json"
            try:
                payload = json.loads(path.read_text())
                if name in {"dynamic", "serving_fixed"}:
                    required = (
                        "runs",
                        "workload",
                        "arrival_rate",
                        "burst_size",
                        "slo_ms",
                    )
                    runs = payload.get("runs")
                    if (
                        not isinstance(runs, dict)
                        or not all(isinstance(runs.get(key), list) for key in ("explicit", "folded"))
                        or len(runs["explicit"]) < 1
                        or len(runs["folded"]) < 1
                    ):
                        raise ValueError("closed-loop artifact must contain explicit and folded runs")
                    _validate_group_metadata(payload, group)
                    _validate_serving_group(payload, group, name)
                else:
                    required = ("summary", "child_artifacts", "selected_examples")
                missing = [key for key in required if key not in payload]
                if missing:
                    raise ValueError(f"missing fields: {missing}")
                if payload.get("failures"):
                    raise ValueError(f"artifact contains failures: {payload['failures']}")
                if name in {"compression", "context"}:
                    _validate_group_metadata(payload, group)
                    if payload.get("seeds") != list(FORMAL_SEEDS):
                        raise ValueError("paired seed schedule is incorrect")
                if name == "compression":
                    if payload.get("max_group_multiplicity") != group.max_group_multiplicity:
                        raise ValueError("compression folding cap does not match matrix")
                    if len(payload["selected_examples"]) != group.expected_prompts:
                        raise ValueError("compression sample count does not match matrix")
                    if payload["summary"].get("num_examples") != group.expected_prompts:
                        raise ValueError("compression summary count does not match matrix")
                elif name == "context":
                    bucket_path = Path(args.root) / "length_buckets" / f"{group.dataset}.json"
                    buckets = json.loads(bucket_path.read_text(encoding="utf-8"))[
                        "bucket_indices"
                    ]
                    expected_prompts = len(buckets[group.axis_value])
                    if group.expected_prompts != expected_prompts:
                        raise ValueError("context matrix count does not match length bucket")
                    if len(payload["selected_examples"]) != expected_prompts:
                        raise ValueError("context sample count does not match length bucket")
                    if payload["summary"].get("num_examples") != expected_prompts:
                        raise ValueError("context summary count does not match length bucket")
                complete += 1
            except Exception as error:
                report["failures"].append({"family": name, "group_id": group.group_id, "error": str(error)})
        report["families"][name] = {"planned": len(groups), "complete": complete}
    _validate_slo(Path(args.root) / "serving_slo_goodput.json", report)
    report["passed"] = not report["failures"] and all(v["complete"] == v["planned"] for v in report["families"].values())
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)


def _validate_group_metadata(payload: dict, group) -> None:
    expected = {
        "model": portable_path(MODELS[group.model]["path"]),
        "algorithm": group.algorithm,
        "dataset": "gpqa_diamond" if group.dataset == "gpqa" else group.dataset,
    }
    particle_field = (
        "particles_per_request"
        if group.experiment in {"serving_fixed", "dynamic_serving"}
        else "particles"
    )
    expected[particle_field] = group.particles
    mismatches = {
        field: {"expected": value, "actual": payload.get(field)}
        for field, value in expected.items()
        if payload.get(field) != value
    }
    if mismatches:
        raise ValueError(f"artifact metadata does not match matrix: {mismatches}")


def _validate_serving_group(payload: dict, group, family: str) -> None:
    if payload.get("trace_seeds") != list(FORMAL_SEEDS) or payload.get("repeats") != len(FORMAL_SEEDS):
        raise ValueError("serving seed schedule is incorrect")
    expected_workload = "steady" if family == "serving_fixed" else group.axis_value
    expected = {
        "concurrency": group.concurrency,
        "horizon": 256,
        "workload": expected_workload,
        "arrival_rate": float(group.concurrency),
        "burst_size": group.concurrency,
        "min_completed_requests": max(200, group.expected_prompts),
        "min_duration_seconds": 900.0,
        "warmup_requests": 10,
        "slo_ms": 1000.0,
        "dataset_indices": list(range(group.expected_prompts)),
    }
    mismatches = {
        field: {"expected": value, "actual": payload.get(field)}
        for field, value in expected.items()
        if payload.get(field) != value
    }
    if mismatches:
        raise ValueError(f"serving configuration does not match matrix: {mismatches}")
    outcomes = {}
    required_metrics = (
        "requests_per_second",
        "logical_particle_tokens_per_second",
        "completion_latency_p50_ms",
        "completion_latency_p95_ms",
        "completion_latency_p99_ms",
        "admission_wait_p95_ms",
        "density_head_ms",
        "peak_kv_pages",
        "physical_transformer_rows",
        "physical_lm_head_rows",
    )
    for representation in ("explicit", "folded"):
        runs = payload["runs"][representation]
        if len(runs) != len(FORMAL_SEEDS):
            raise ValueError(f"serving {representation} repeat count is incorrect")
        outcomes[representation] = [run.get("outcome", "ok") for run in runs]
        for run, outcome in zip(runs, outcomes[representation]):
            if outcome not in ("ok", "oom"):
                raise ValueError(f"serving {representation} outcome is invalid: {outcome}")
            if outcome == "oom":
                continue
            if any(run.get(metric) is None for metric in required_metrics):
                raise ValueError(f"serving {representation} metrics are incomplete")
            if run["completed_requests"] < payload["min_completed_requests"]:
                raise ValueError(f"serving {representation} completed too few requests")
            measured_indices = {
                record["dataset_index"]
                for record in run["records"]
                if record["measured"]
            }
            if measured_indices != set(range(group.expected_prompts)):
                raise ValueError(f"serving {representation} did not measure the full split")
            if run["duration_seconds"] < payload["min_duration_seconds"]:
                raise ValueError(f"serving {representation} duration is too short")
    if any(
        explicit == "ok" and folded == "oom"
        for explicit, folded in zip(outcomes["explicit"], outcomes["folded"])
    ):
        raise ValueError("folded serving OOMed while the explicit baseline completed")


def _validate_slo(path: Path, report: dict) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("scope") != "pluralgen_extension_serving_slo_goodput":
            raise ValueError("unexpected SLO artifact scope")
        if payload.get("reference_concurrency") != 2:
            raise ValueError("SLO reference must use the minimum measured c=2")
        if tuple(payload.get("deadline_factors", ())) != SLO_FACTORS:
            raise ValueError("SLO deadline factors are incomplete")
        families = payload.get("families", [])
        if len(families) != 32:
            raise ValueError(f"SLO family inventory is {len(families)}, not 32")
        counts = {"serving_fixed": 0, "dynamic": 0}
        for family in families:
            if family.get("reference_concurrency") != 2:
                raise ValueError("SLO family has an invalid reference concurrency")
            reference_p95 = family.get("reference_explicit_p95_ms")
            if not isinstance(reference_p95, (int, float)) or reference_p95 <= 0:
                raise ValueError("SLO family has no valid explicit P95 reference")
            for name, expected in (("serving_fixed", 4), ("dynamic", 12)):
                analyses = family.get("analyses", {}).get(name, [])
                if len(analyses) != expected:
                    raise ValueError(f"SLO {name} family inventory is incomplete")
                counts[name] += len(analyses)
                for analysis in analyses:
                    curves = analysis.get("curves", {})
                    for representation in ("explicit", "folded"):
                        points = curves.get(representation, [])
                        if len(points) != len(SLO_FACTORS):
                            raise ValueError("SLO curve is incomplete")
                        if any(
                            point.get("median_goodput_requests_per_second") is None
                            or point.get("median_ontime_rate") is None
                            for point in points
                        ):
                            raise ValueError("SLO curve has missing metrics")
        if counts != {"serving_fixed": 128, "dynamic": 384}:
            raise ValueError(f"SLO configuration inventory is incorrect: {counts}")
        report["serving_slo"] = {
            "artifact": portable_path(path),
            "families": len(families),
            "configurations": counts,
        }
    except Exception as error:
        report["failures"].append(
            {"family": "serving_slo", "group_id": "matrix", "error": str(error)}
        )


if __name__ == "__main__":
    main()
