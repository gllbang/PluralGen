from __future__ import annotations

import argparse
import copy
import hashlib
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

from sglang.srt.pluralgen.evaluation.adapters import load_dataset_adapter
from sglang.srt.pluralgen.evaluation.aggregate import summarize_paired_artifacts

from benchmark.pluralgen.anonymity import portable_command, portable_path
from benchmark.pluralgen.reproducibility import collect_reproducibility
from benchmark.pluralgen.seed_schedule import resolve_seeds


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_source(dataset: str) -> Path:
    if dataset == "gsm8k":
        return (
            PROJECT_ROOT
            / "benchmark/pluralgen/datasets/gsm8k/main/test-00000-of-00001.parquet"
        )
    if dataset == "math500":
        return PROJECT_ROOT / "third_party" / "ASMC" / "data" / "MATH500.json"
    if dataset == "gpqa":
        return (
            PROJECT_ROOT
            / "benchmark/pluralgen/datasets/gpqa_diamond/test/gpqa_diamond.parquet"
        )
    if dataset == "aime_2026":
        return (
            PROJECT_ROOT
            / "benchmark/pluralgen/datasets/aime_2026/data/train-00000-of-00001.parquet"
        )
    raise ValueError(f"unsupported dataset: {dataset}")


def main() -> None:
    args = parse_args()
    if args.max_group_multiplicity is not None and args.max_group_multiplicity <= 0:
        raise ValueError("max-group-multiplicity must be positive")
    seeds = resolve_seeds(args.seed, args.repeats, args.seeds)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or "," in visible:
        raise RuntimeError("paired dataset runner requires exactly one visible GPU")
    max_running_requests = args.max_running_requests or 2 * args.particles
    cuda_graph_max_bs = args.cuda_graph_max_bs or args.particles
    adapter = load_dataset_adapter(args.dataset, PROJECT_ROOT)
    indices = list(dict.fromkeys(args.indices))
    if not indices or any(
        index < 0 or index >= len(adapter.examples) for index in indices
    ):
        raise ValueError("dataset indices are empty, duplicated-only, or out of range")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    child_dir = (
        Path(args.child_dir)
        if args.child_dir is not None
        else output.parent / f"{output.stem}_runs"
    )
    child_dir.mkdir(parents=True, exist_ok=True)
    payloads = []
    failures = []
    selected_manifest = []
    for index in indices:
        example = adapter.examples[index]
        prompt = adapter.format_prompt(example)
        selected_manifest.append(
            {
                "dataset_index": index,
                "example_id": example.example_id,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "answer_sha256": hashlib.sha256(
                    example.answer.encode("utf-8")
                ).hexdigest(),
            }
        )

    pending_indices = []
    for index in indices:
        child_output = child_dir / f"index_{index:04d}.json"
        if args.skip_existing and child_output.exists():
            try:
                payload = _project_child_payload(
                    json.loads(child_output.read_text(encoding="utf-8")), args
                )
                _validate_child_payload(
                    payload,
                    args,
                    adapter_name=adapter.name,
                    dataset_index=index,
                    horizon=args.horizon or adapter.max_new_tokens,
                    max_running_requests=max_running_requests,
                    cuda_graph_max_bs=cuda_graph_max_bs,
                )
                continue
            except (OSError, json.JSONDecodeError, ValueError):
                pass
        pending_indices.append(index)
    capacity_fallback_indices = []
    if pending_indices and not args.per_prompt_process:
        remaining = list(pending_indices)
        while remaining:
            prior_oom = (
                _manifest_oom_index(child_dir / "persistent_manifest.json")
                if args.retry_oom_with_capacity_horizon
                else None
            )
            if prior_oom in remaining:
                fallback_returncode = _run_capacity_fallback(
                    args,
                    prior_oom,
                    child_dir / f"index_{prior_oom:04d}.json",
                    max_running_requests=max_running_requests,
                    cuda_graph_max_bs=cuda_graph_max_bs,
                )
                if fallback_returncode != 0:
                    failures.append(
                        {
                            "dataset_index": prior_oom,
                            "returncode": fallback_returncode,
                            "capacity_horizon_fallback": True,
                        }
                    )
                    break
                capacity_fallback_indices.append(prior_oom)
                remaining.remove(prior_oom)
                continue

            command = _child_command(
                args,
                max_running_requests=max_running_requests,
                cuda_graph_max_bs=cuda_graph_max_bs,
            )
            command.extend(
                [
                    "--dataset-indices",
                    *(str(index) for index in remaining),
                    "--output-dir",
                    str(child_dir),
                    "--output",
                    str(child_dir / "persistent_manifest.json"),
                ]
            )
            completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
            if completed.returncode == 0:
                break
            oom_index = (
                _manifest_oom_index(child_dir / "persistent_manifest.json")
                if args.retry_oom_with_capacity_horizon
                else None
            )
            if oom_index not in remaining:
                failures.append(
                    {
                        "dataset_indices": remaining,
                        "returncode": completed.returncode,
                        "persistent_manifest": str(
                            child_dir / "persistent_manifest.json"
                        ),
                    }
                )
                break
            fallback_returncode = _run_capacity_fallback(
                args,
                oom_index,
                child_dir / f"index_{oom_index:04d}.json",
                max_running_requests=max_running_requests,
                cuda_graph_max_bs=cuda_graph_max_bs,
            )
            if fallback_returncode != 0:
                failures.append(
                    {
                        "dataset_index": oom_index,
                        "returncode": fallback_returncode,
                        "capacity_horizon_fallback": True,
                    }
                )
                break
            capacity_fallback_indices.append(oom_index)
            remaining = [
                index
                for index in remaining
                if not (child_dir / f"index_{index:04d}.json").exists()
            ]

    for index in indices:
        child_output = child_dir / f"index_{index:04d}.json"
        if args.per_prompt_process and index in pending_indices:
            command = _child_command(
                args,
                max_running_requests=max_running_requests,
                cuda_graph_max_bs=cuda_graph_max_bs,
            )
            command.extend(
                ["--dataset-index", str(index), "--output", str(child_output)]
            )
            completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
            if completed.returncode != 0:
                failures.append(
                    {"dataset_index": index, "returncode": completed.returncode}
                )
                continue
        try:
            payload = _project_child_payload(
                json.loads(child_output.read_text(encoding="utf-8")), args
            )
            _validate_child_payload(
                payload,
                args,
                adapter_name=adapter.name,
                dataset_index=index,
                horizon=args.horizon or adapter.max_new_tokens,
                max_running_requests=max_running_requests,
                cuda_graph_max_bs=cuda_graph_max_bs,
            )
            payloads.append(payload)
        except (OSError, json.JSONDecodeError) as error:
            failures.append({"dataset_index": index, "error": str(error)})
        except ValueError as error:
            failures.append({"dataset_index": index, "error": str(error)})

    manifest_bytes = json.dumps(
        selected_manifest, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    result = {
        "created_unix": time.time(),
        "command": portable_command(sys.argv),
        "dataset": adapter.name,
        "dataset_source": str(_dataset_source(args.dataset).relative_to(PROJECT_ROOT)),
        "dataset_source_sha256": _sha256(_dataset_source(args.dataset)),
        "selected_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "selected_examples": selected_manifest,
        "algorithm": args.algorithm,
        "model": portable_path(args.model),
        "reproducibility": collect_reproducibility(args.model),
        "particles": args.particles,
        "horizon": args.horizon or adapter.max_new_tokens,
        "repeats": args.repeats,
        "seed": args.seed,
        "seeds": list(seeds),
        "source_seed_schedules": sorted(
            {
                tuple(payload.get("source_seeds", payload["seeds"]))
                for payload in payloads
            }
        ),
        "shape_table_source": portable_path(args.shape_table),
        "ablation": args.ablation,
        "max_group_multiplicity": args.max_group_multiplicity,
        "max_running_requests": max_running_requests,
        "cuda_graph_max_bs": cuda_graph_max_bs,
        "max_total_tokens": args.max_total_tokens,
        "cap_horizon_to_capacity": args.cap_horizon_to_capacity,
        "retry_oom_with_capacity_horizon": args.retry_oom_with_capacity_horizon,
        "capacity_fallback_indices": sorted(
            {
                payload["dataset_index"]
                for payload in payloads
                if payload.get("capacity_horizon_cap") is not None
            }
        ),
        "bootstrap_samples": args.bootstrap_samples,
        "cuda_visible_devices": visible,
        "failures": failures,
        "child_artifacts": [
            str(
                (child_dir / f"index_{index:04d}.json")
                .resolve()
                .relative_to(PROJECT_ROOT)
            )
            for index in indices
        ],
        "summary": (
            summarize_paired_artifacts(
                payloads, bootstrap_samples=args.bootstrap_samples, seed=args.seed
            )
            if not failures
            else None
        ),
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "summary": result["summary"]}))
    if failures:
        raise RuntimeError(f"{len(failures)} paired dataset children failed")


def _child_command(
    args, *, max_running_requests: int, cuda_graph_max_bs: int
) -> list[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "benchmark/pluralgen/run_sglang_cached_real.py"),
        "--model",
        args.model,
        "--algorithm",
        args.algorithm,
        "--ablation",
        args.ablation,
        "--dataset",
        args.dataset,
        "--particles",
        str(args.particles),
        "--repeats",
        str(args.repeats),
        "--seed",
        str(args.seed),
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--max-running-requests",
        str(max_running_requests),
        "--cuda-graph-max-bs",
        str(cuda_graph_max_bs),
    ]
    max_group_multiplicity = getattr(args, "max_group_multiplicity", None)
    if max_group_multiplicity is not None:
        command.extend(
            ["--max-group-multiplicity", str(max_group_multiplicity)]
        )
    seeds = getattr(args, "seeds", None)
    if seeds is not None:
        command.extend(["--seeds", *(str(seed) for seed in seeds)])
    if args.horizon is not None:
        command.extend(["--horizon", str(args.horizon)])
    if getattr(args, "fixed_horizon", False):
        command.append("--fixed-horizon")
    shape_table = getattr(args, "shape_table", None)
    if shape_table is not None:
        command.extend(["--shape-table", shape_table])
    if args.disable_cuda_graph:
        command.append("--disable-cuda-graph")
    if getattr(args, "cap_horizon_to_capacity", False):
        command.append("--cap-horizon-to-capacity")
    return command


def _manifest_oom_index(path: Path) -> int | None:
    try:
        failures = json.loads(path.read_text(encoding="utf-8")).get("failures", [])
    except (OSError, json.JSONDecodeError):
        return None
    for failure in failures:
        error = str(failure.get("error", "")).lower()
        if "out of memory" in error and isinstance(failure.get("dataset_index"), int):
            return failure["dataset_index"]
    return None


def _run_capacity_fallback(
    args,
    dataset_index: int,
    output: Path,
    *,
    max_running_requests: int,
    cuda_graph_max_bs: int,
) -> int:
    command = _child_command(
        args,
        max_running_requests=max_running_requests,
        cuda_graph_max_bs=cuda_graph_max_bs,
    )
    if "--cap-horizon-to-capacity" not in command:
        command.append("--cap-horizon-to-capacity")
    command.extend(
        ["--dataset-index", str(dataset_index), "--output", str(output)]
    )
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode


def _validate_child_payload(
    payload: dict,
    args,
    *,
    adapter_name: str,
    dataset_index: int,
    horizon: int,
    max_running_requests: int,
    cuda_graph_max_bs: int,
) -> None:
    expected = {
        "model": portable_path(args.model),
        "algorithm": args.algorithm,
        "ablation": args.ablation,
        "dataset": adapter_name,
        "dataset_index": dataset_index,
        "particles": args.particles,
        "horizon": horizon,
        "repeats": args.repeats,
        "seed": args.seed,
        "seeds": list(
            resolve_seeds(args.seed, args.repeats, getattr(args, "seeds", None))
        ),
        "max_total_tokens": args.max_total_tokens,
        "max_running_requests": max_running_requests,
        "cuda_graph_max_bs": cuda_graph_max_bs,
        "cuda_graph": not args.disable_cuda_graph,
        "shape_table_source": portable_path(getattr(args, "shape_table", None)),
        "max_group_multiplicity": getattr(args, "max_group_multiplicity", None),
    }
    if getattr(args, "fixed_horizon", False):
        expected["fixed_horizon"] = True
    mismatches = {
        key: {"expected": value, "actual": payload.get(key)}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    cap_enabled = getattr(args, "cap_horizon_to_capacity", False)
    fallback_enabled = getattr(args, "retry_oom_with_capacity_horizon", False)
    actual_cap_enabled = payload.get("capacity_horizon_cap") is not None
    if actual_cap_enabled != cap_enabled and not (
        fallback_enabled and not cap_enabled and actual_cap_enabled
    ):
        mismatches["capacity_horizon_cap"] = {
            "expected": "a finite cap" if cap_enabled else None,
            "actual": payload.get("capacity_horizon_cap"),
        }
    if actual_cap_enabled:
        capacity_horizon = payload["capacity_horizon_cap"]
        effective = payload.get("effective_horizon")
        if not isinstance(capacity_horizon, int) or capacity_horizon <= 0:
            mismatches["capacity_horizon_cap"] = {
                "expected": "a positive integer",
                "actual": capacity_horizon,
            }
        if (
            not isinstance(effective, int)
            or effective <= 0
            or not isinstance(capacity_horizon, int)
            or effective > capacity_horizon
        ):
            mismatches["effective_horizon"] = {
                "expected": "a positive integer no greater than the capacity cap",
                "actual": effective,
            }
        runs = payload.get("runs")
        if not isinstance(runs, dict) or any(
            not isinstance(runs.get(representation), list)
            or len(runs[representation]) != args.repeats
            for representation in ("explicit", "folded")
        ):
            mismatches["runs"] = {
                "expected": f"{args.repeats} explicit and folded runs",
                "actual": None if not isinstance(runs, dict) else {
                    key: len(value) if isinstance(value, list) else None
                    for key, value in runs.items()
                },
            }
    if mismatches:
        raise ValueError(f"child artifact configuration mismatch: {mismatches}")


def _project_child_payload(payload: dict, args) -> dict:
    """Select requested runs from a compatible artifact with extra seeds."""

    expected_seeds = list(
        resolve_seeds(args.seed, args.repeats, getattr(args, "seeds", None))
    )
    actual_seeds = payload.get("seeds")
    if actual_seeds == expected_seeds:
        return payload
    if not isinstance(actual_seeds, list) or not set(expected_seeds).issubset(
        actual_seeds
    ):
        return payload

    projected = copy.deepcopy(payload)
    projected_runs = {}
    for representation in ("explicit", "folded"):
        runs = payload.get("runs", {}).get(representation)
        if not isinstance(runs, list):
            raise ValueError(
                f"child artifact cannot project missing {representation} runs"
            )
        by_seed = {}
        for run in runs:
            measurement_seed = run.get("seed")
            if measurement_seed in by_seed:
                raise ValueError(
                    f"child artifact has duplicate {representation} seed "
                    f"{measurement_seed}"
                )
            by_seed[measurement_seed] = run
        missing = [seed for seed in expected_seeds if seed not in by_seed]
        if missing:
            raise ValueError(
                f"child artifact lacks requested {representation} seeds {missing}"
            )
        projected_runs[representation] = [by_seed[seed] for seed in expected_seeds]

    projected["source_seeds"] = payload.get("source_seeds", actual_seeds)
    projected["seed_projection"] = {
        "source": list(actual_seeds),
        "selected": expected_seeds,
    }
    projected["repeats"] = len(expected_seeds)
    projected["seeds"] = expected_seeds
    projected["runs"] = projected_runs
    explicit_ms = statistics.median(
        run["latency_ms"] for run in projected_runs["explicit"]
    )
    folded_ms = statistics.median(
        run["latency_ms"] for run in projected_runs["folded"]
    )
    projected["explicit_median_ms"] = explicit_ms
    projected["folded_median_ms"] = folded_ms
    projected["speedup"] = explicit_ms / folded_ms
    projected["coupled_trajectory_matches"] = [
        explicit["trajectory_digest"] == folded["trajectory_digest"]
        for explicit, folded in zip(
            projected_runs["explicit"], projected_runs["folded"], strict=True
        )
    ]
    for representation in ("explicit", "folded"):
        runs = projected_runs[representation]
        correct = [run["correct"] for run in runs if run.get("correct") is not None]
        projected[f"{representation}_accuracy"] = (
            statistics.mean(correct) if correct else None
        )
        projected[f"{representation}_parsed_rate"] = (
            statistics.mean(run["parsed"] for run in runs)
            if runs and correct
            else None
        )
    return projected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=str(PROJECT_ROOT / "models/Qwen2.5-Math-1.5B-Instruct")
    )
    parser.add_argument("--algorithm", choices=("asmc", "power_smc"), default="asmc")
    parser.add_argument("--shape-table")
    parser.add_argument(
        "--ablation",
        choices=(
            "full",
            "no_persistent_folding",
            "no_count_density_head",
            "no_shape_specialization",
            "no_pluralgen_cuda_graph",
        ),
        default="full",
    )
    parser.add_argument(
        "--dataset",
        choices=("gsm8k", "math500", "gpqa", "aime_2026"),
        required=True,
    )
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument(
        "--max-group-multiplicity",
        type=int,
        help="maximum logical particles represented by one folded physical row",
    )
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--fixed-horizon", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--mem-fraction-static", type=float, default=1.0)
    parser.add_argument("--max-total-tokens", type=int, default=8192)
    parser.add_argument("--cap-horizon-to-capacity", action="store_true")
    parser.add_argument(
        "--retry-oom-with-capacity-horizon",
        action="store_true",
        help=(
            "retry only an OOM prompt with a deterministic KV-capacity horizon "
            "and then continue the remaining prompts"
        ),
    )
    parser.add_argument("--max-running-requests", type=int)
    parser.add_argument("--cuda-graph-max-bs", type=int)
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--per-prompt-process", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--child-dir")
    parser.add_argument(
        "--output", default="artifacts/pluralgen/quality/paired_dataset.json"
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
