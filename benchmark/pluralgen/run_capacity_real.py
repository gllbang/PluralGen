from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.pluralgen.anonymity import portable_command, portable_path
from benchmark.pluralgen.reproducibility import collect_reproducibility
from benchmark.pluralgen.seed_schedule import resolve_seeds


def classify_outcome(returncode: int, output_text: str, artifact_exists: bool) -> str:
    if returncode == 0 and artifact_exists:
        return "ok"
    lowered = output_text.lower()
    oom_markers = (
        "cuda out of memory",
        "torch.outofmemoryerror",
        "cuda error: out of memory",
        "out of memory. try to lower your batch size",
        "not enough memory for memory pool",
        "failed to allocate memory",
    )
    return "oom" if any(marker in lowered for marker in oom_markers) else "error"


def build_child_command(
    args,
    *,
    particles: int,
    horizon: int,
    representation: str,
    artifact: Path,
    prompt_dir: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "benchmark/pluralgen/run_sglang_cached_real.py"),
        "--model",
        args.model,
        "--algorithm",
        args.algorithm,
        "--dataset",
        args.dataset,
        "--fixed-horizon",
        "--particles",
        str(particles),
        "--horizon",
        str(horizon),
        "--representations",
        representation,
        "--repeats",
        str(args.repeats),
        "--seed",
        str(args.seed),
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--max-running-requests",
        str(2 * particles),
        "--cuda-graph-max-bs",
        str(particles),
        "--output",
        str(artifact),
    ]
    seeds = getattr(args, "seeds", None)
    if seeds is not None:
        command.extend(["--seeds", *(str(seed) for seed in seeds)])
    dataset_indices = getattr(args, "dataset_indices", None)
    if dataset_indices is None:
        command.extend(["--dataset-index", str(args.dataset_index)])
    else:
        if prompt_dir is None:
            raise ValueError("multi-prompt capacity child requires prompt_dir")
        command.extend(
            [
                "--dataset-indices",
                *(str(index) for index in dataset_indices),
                "--output-dir",
                str(prompt_dir),
                "--skip-existing",
            ]
        )
    if args.disable_cuda_graph:
        command.append("--disable-cuda-graph")
    shape_table = getattr(args, "shape_table", None)
    if shape_table is not None:
        command.extend(["--shape-table", shape_table])
    return command


def main() -> None:
    args = parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or "," in visible:
        raise RuntimeError("capacity runner requires exactly one visible GPU")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    child_dir = (
        Path(args.child_dir)
        if args.child_dir is not None
        else output.parent / f"{output.stem}_runs"
    )
    child_dir.mkdir(parents=True, exist_ok=True)
    if args.refresh_only:
        _refresh_manifest(output)
        print(json.dumps({"output": str(output), "refreshed": True}))
        return
    result = _load_or_create_result(output, args, visible)
    existing_points = {
        (point["horizon"], point["particles"]): point for point in result["points"]
    }

    for horizon in args.horizons:
        for particles in args.particles:
            point = existing_points.get((horizon, particles))
            if point is None:
                point = {
                    "horizon": horizon,
                    "particles": particles,
                    "representations": {},
                }
                result["points"].append(point)
                existing_points[(horizon, particles)] = point
            for representation in ("explicit", "folded"):
                stem = f"h{horizon}_n{particles}_{representation}"
                artifact = child_dir / f"{stem}.json"
                log_path = child_dir / f"{stem}.log"
                prompt_dir = child_dir / f"{stem}_prompts"
                previous = point["representations"].get(representation)
                if _record_reusable(previous, artifact, log_path):
                    continue
                command = build_child_command(
                    args,
                    particles=particles,
                    horizon=horizon,
                    representation=representation,
                    artifact=artifact,
                    prompt_dir=prompt_dir,
                )
                started = time.perf_counter()
                completed = subprocess.run(
                    command,
                    cwd=PROJECT_ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                elapsed_s = time.perf_counter() - started
                combined_output = completed.stdout + completed.stderr
                log_path.write_text(combined_output, encoding="utf-8")
                outcome = classify_outcome(
                    completed.returncode, combined_output, artifact.exists()
                )
                record = {
                    "outcome": outcome,
                    "returncode": completed.returncode,
                    "elapsed_s": elapsed_s,
                    "artifact": str(artifact.resolve().relative_to(PROJECT_ROOT)),
                    "log": str(log_path.resolve().relative_to(PROJECT_ROOT)),
                }
                if outcome == "ok":
                    record.update(_artifact_summary(artifact, representation))
                point["representations"][representation] = record
                _checkpoint(output, result)
                print(
                    json.dumps(
                        {
                            "horizon": horizon,
                            "particles": particles,
                            "representation": representation,
                            "outcome": outcome,
                            "elapsed_s": elapsed_s,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            _add_paired_summary(point)
            _checkpoint(output, result)

    print(json.dumps({"output": str(output), "points": result["points"]}))


def _load_or_create_result(output: Path, args, visible: str) -> dict:
    expected = {
        "model": portable_path(args.model),
        "algorithm": args.algorithm,
        "shape_table_source": portable_path(args.shape_table),
        "dataset": args.dataset,
        "dataset_indices": _requested_indices(args),
        "particles": args.particles,
        "horizons": args.horizons,
        "repeats": args.repeats,
        "seed": args.seed,
        "seeds": list(
            resolve_seeds(args.seed, args.repeats, getattr(args, "seeds", None))
        ),
        "fixed_horizon": True,
        "max_total_tokens": args.max_total_tokens,
    }
    if output.exists() and not args.no_resume:
        result = json.loads(output.read_text(encoding="utf-8"))
        requested_indices = expected["dataset_indices"]
        actual_indices = result.get("dataset_indices")
        projecting_prompt_subset = (
            isinstance(actual_indices, list)
            and actual_indices != requested_indices
            and actual_indices[: len(requested_indices)] == requested_indices
        )
        mismatches = {
            key: {"expected": value, "actual": result.get(key)}
            for key, value in expected.items()
            if result.get(key) != value
            and not (key == "dataset_indices" and projecting_prompt_subset)
        }
        if mismatches:
            raise ValueError(
                f"existing capacity artifact configuration mismatch: {mismatches}"
            )
        if not isinstance(result.get("points"), list):
            raise ValueError("existing capacity artifact has no points list")
        if projecting_prompt_subset:
            result["source_dataset_indices"] = actual_indices
            result["dataset_indices"] = requested_indices
            for point in result["points"]:
                projected_records = {}
                for name, record in point.get("representations", {}).items():
                    if record.get("outcome") == "oom":
                        projected_records[name] = record
                        continue
                    if record.get("outcome") != "ok":
                        continue
                    artifact = PROJECT_ROOT / record.get("artifact", "")
                    if _project_multi_prompt_manifest(artifact, requested_indices):
                        projected = dict(record)
                        projected.update(_artifact_summary(artifact, name))
                        projected_records[name] = projected
                point["representations"] = projected_records
        result["cuda_visible_devices"] = visible
        result["command"] = portable_command(sys.argv)
        result["resumed_unix"] = time.time()
        return result
    return {
        "schema": "pluralgen_capacity_v2",
        "created_unix": time.time(),
        "command": portable_command(sys.argv),
        "cuda_visible_devices": visible,
        **expected,
        "reproducibility": collect_reproducibility(args.model),
        "points": [],
    }


def _record_reusable(record: dict | None, artifact: Path, log: Path) -> bool:
    if not record:
        return False
    if record.get("outcome") == "oom":
        return log.exists()
    return record.get("outcome") == "ok" and artifact.exists() and log.exists()


def _project_multi_prompt_manifest(artifact: Path, indices: list[int]) -> bool:
    """Restrict a completed manifest to a fixed prompt prefix in place."""
    if not artifact.exists():
        return False
    try:
        payload = json.loads(artifact.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if payload.get("scope") != "sglang_persistent_multi_prompt_paired":
        return False
    children = {
        Path(path).name: path for path in payload.get("child_artifacts", [])
    }
    names = [f"index_{index:04d}.json" for index in indices]
    if any(name not in children for name in names):
        return False
    payload["source_requested_indices"] = payload.get("requested_indices")
    payload["requested_indices"] = indices
    payload["completed_indices"] = indices
    payload["failures"] = []
    payload["child_artifacts"] = [children[name] for name in names]
    temporary = artifact.with_suffix(artifact.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(artifact)
    return True


def _requested_indices(args) -> list[int]:
    indices = getattr(args, "dataset_indices", None)
    return list(indices) if indices is not None else [args.dataset_index]


def _artifact_summary(artifact: Path, representation: str) -> dict:
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    if payload.get("scope") == "sglang_persistent_multi_prompt_paired":
        child_paths = [Path(path) for path in payload["child_artifacts"]]
        payloads = [
            json.loads(path.read_text(encoding="utf-8")) for path in child_paths
        ]
    else:
        payloads = [payload]
    if not payloads:
        raise ValueError("capacity artifact has no completed prompt payloads")
    runs = [run for child in payloads for run in child["runs"][representation]]
    prompt_medians = [child[f"{representation}_median_ms"] for child in payloads]
    median_ms = statistics.median(prompt_medians)
    horizon = payloads[0]["horizon"]
    particles = payloads[0]["particles"]
    return {
        "num_prompts": len(payloads),
        "median_ms": median_ms,
        "latency_ms_per_decode_step": median_ms / horizon,
        "logical_particle_tokens_per_s": (particles * horizon * 1000.0 / median_ms),
        "peak_kv_pages": max(run["peak_kv_pages"] for run in runs),
        "physical_transformer_rows": [run["physical_transformer_rows"] for run in runs],
        "physical_lm_head_rows": [run["physical_lm_head_rows"] for run in runs],
        "nvml_process_peak_bytes": max(run["nvml_process_peak_bytes"] for run in runs),
        "torch_peak_allocated_delta_bytes": max(
            run["torch_peak_allocated_delta_bytes"] for run in runs
        ),
    }


def _add_paired_summary(point: dict) -> None:
    explicit = point["representations"]["explicit"]
    folded = point["representations"]["folded"]
    point["both_succeeded"] = explicit["outcome"] == folded["outcome"] == "ok"
    point["speedup"] = (
        explicit["median_ms"] / folded["median_ms"] if point["both_succeeded"] else None
    )
    if not point["both_succeeded"]:
        point["peak_kv_reduction"] = None
        point["transformer_row_reduction"] = None
        point["lm_head_row_reduction"] = None
        return
    point["peak_kv_reduction"] = 1.0 - (
        folded["peak_kv_pages"] / explicit["peak_kv_pages"]
    )
    point["transformer_row_reduction"] = 1.0 - (
        statistics.median(folded["physical_transformer_rows"])
        / statistics.median(explicit["physical_transformer_rows"])
    )
    point["lm_head_row_reduction"] = 1.0 - (
        statistics.median(folded["physical_lm_head_rows"])
        / statistics.median(explicit["physical_lm_head_rows"])
    )


def _refresh_manifest(output: Path) -> None:
    result = json.loads(output.read_text(encoding="utf-8"))
    for point in result["points"]:
        for representation, record in point["representations"].items():
            if record["outcome"] == "error":
                log = PROJECT_ROOT / record["log"]
                artifact = PROJECT_ROOT / record["artifact"]
                if log.exists():
                    record["outcome"] = classify_outcome(
                        record.get("returncode", 1),
                        log.read_text(encoding="utf-8"),
                        artifact.exists(),
                    )
            if record["outcome"] != "ok":
                continue
            artifact = PROJECT_ROOT / record["artifact"]
            record.update(_artifact_summary(artifact, representation))
        _add_paired_summary(point)
    result["refreshed_unix"] = time.time()
    _checkpoint(output, result)


def _checkpoint(output: Path, result: dict) -> None:
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models/Qwen2.5-Math-7B-Instruct"))
    parser.add_argument("--algorithm", choices=("asmc", "power_smc"), default="asmc")
    parser.add_argument("--shape-table")
    parser.add_argument(
        "--dataset",
        choices=("gsm8k", "math500", "gpqa", "aime_2026"),
        default="math500",
    )
    parser.add_argument("--dataset-index", type=int, default=0)
    parser.add_argument("--dataset-indices", type=int, nargs="+")
    parser.add_argument("--particles", type=int, nargs="+", required=True)
    parser.add_argument("--horizons", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--mem-fraction-static", type=float, default=0.9)
    parser.add_argument("--max-total-tokens", type=int, default=65_536)
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--refresh-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--child-dir")
    parser.add_argument(
        "--output", default="artifacts/pluralgen/capacity/capacity_matrix.json"
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
