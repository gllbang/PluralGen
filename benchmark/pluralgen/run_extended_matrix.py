"""Run one extension family in an isolated, resumable artifact root."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.pluralgen.anonymity import portable_command, portable_path

from benchmark.pluralgen.experiment_matrix import MODELS
from benchmark.pluralgen.formal_experiment_matrix import DATASET_SIZES, FORMAL_SEEDS
from benchmark.pluralgen.extended_experiment_matrix import (
    compression_groups,
    dynamic_serving_groups,
    fixed_serving_groups,
    length_groups,
)

DATASETS = ("gsm8k", "math500", "gpqa", "aime_2026")
SHAPES = {
    model: str(PROJECT_ROOT / "configs" / f"{model}_serving_shape_table.json")
    for model in MODELS
}


def _indices(dataset: str) -> list[int]:
    return list(range(DATASET_SIZES[dataset]))


def _run(
    command: list[str],
    output: Path,
    env: dict[str, str],
    experiment: str,
    expected_indices: list[int] | None = None,
) -> int:
    if output.exists():
        try:
            payload = json.loads(output.read_text())
            if experiment in {"serving_fixed", "dynamic"}:
                runs = payload.get("runs")
                complete = (
                    isinstance(runs, dict)
                    and all(isinstance(runs.get(key), list) for key in ("explicit", "folded"))
                    and len(runs["explicit"]) == len(FORMAL_SEEDS)
                    and len(runs["folded"]) == len(FORMAL_SEEDS)
                    and payload.get("trace_seeds") == list(FORMAL_SEEDS)
                    and payload.get("dataset_indices") == expected_indices
                    and payload.get("min_completed_requests")
                    == max(200, len(expected_indices or []))
                    and all(
                        run.get("outcome") == "oom"
                        or (
                            run.get("outcome") == "ok"
                            and {
                                record.get("dataset_index")
                                for record in run.get("records", [])
                                if isinstance(record, dict) and record.get("measured")
                            }
                            == set(expected_indices or [])
                        )
                        for representation in ("explicit", "folded")
                        for run in runs[representation]
                    )
                )
            else:
                selected = payload.get("selected_examples")
                summary = payload.get("summary")
                complete = (
                    payload.get("failures", []) == []
                    and isinstance(summary, dict)
                    and payload.get("seeds") == list(FORMAL_SEEDS)
                    and isinstance(selected, list)
                    and len(selected) == len(expected_indices or [])
                    and [
                        example.get("dataset_index")
                        for example in selected
                        if isinstance(example, dict)
                    ] == expected_indices
                    and summary.get("num_examples") == len(expected_indices or [])
                )
            if complete:
                return 0
        except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError):
            pass
    output.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.run([str(argument) for argument in command], cwd=PROJECT_ROOT, env=env, check=False).returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("compression", "context", "serving_fixed", "dynamic"), required=True)
    parser.add_argument("--output-root", default="artifacts/pluralgen/extensions")
    parser.add_argument(
        "--length-bucket-root",
        default="artifacts/pluralgen/extensions/length_buckets",
        help="read-only tokenizer bucket manifest directory for context runs",
    )
    parser.add_argument("--gpu", default="3")
    parser.add_argument("--limit", type=int, help="run only the first N groups, for smoke testing")
    parser.add_argument("--run", action="store_true", help="execute commands; otherwise print the plan")
    parser.add_argument("--smoke", action="store_true", help="use four prompts and short Serving duration")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--exclude-group-id",
        action="append",
        default=[],
        help="skip this exact group ID; may be repeated",
    )
    parser.add_argument(
        "--only-group-id",
        action="append",
        default=[],
        help="run only this exact group ID; may be repeated",
    )
    parser.add_argument(
        "--exclude-particles",
        action="append",
        default=[],
        type=int,
        help="skip groups with this particle count; may be repeated",
    )
    parser.add_argument(
        "--only-particles",
        action="append",
        default=[],
        type=int,
        help="run only groups with this particle count; may be repeated",
    )
    parser.add_argument(
        "--max-group-multiplicity",
        type=int,
        help=(
            "override the folded group cap for isolated paired rechecks; "
            "use a separate output root when changing a frozen matrix point"
        ),
    )
    parser.add_argument(
        "--context-fixed-horizon",
        action="store_true",
        help="compare equal generated-token work in context experiments",
    )
    parser.add_argument("--context-horizon", type=int, default=256)
    parser.add_argument(
        "--shape-table-override",
        help="use this frozen shape table for every selected group",
    )
    args = parser.parse_args()
    if args.max_group_multiplicity is not None and args.max_group_multiplicity <= 0:
        raise ValueError("max-group-multiplicity must be positive")
    if args.context_fixed_horizon and args.experiment != "context":
        raise ValueError("context-fixed-horizon is valid only for context experiments")
    if args.context_horizon <= 0:
        raise ValueError("context-horizon must be positive")
    all_groups = {"compression": compression_groups, "context": length_groups, "serving_fixed": fixed_serving_groups, "dynamic": dynamic_serving_groups}[args.experiment]()
    known_group_ids = {group.group_id for group in all_groups}
    requested_group_ids = set(args.exclude_group_id) | set(args.only_group_id)
    unknown_group_ids = sorted(requested_group_ids - known_group_ids)
    if unknown_group_ids:
        raise ValueError(f"unknown {args.experiment} group IDs: {unknown_group_ids}")
    overlap = sorted(set(args.exclude_group_id) & set(args.only_group_id))
    if overlap:
        raise ValueError(f"group IDs cannot be both included and excluded: {overlap}")
    particle_overlap = sorted(
        set(args.exclude_particles) & set(args.only_particles)
    )
    if particle_overlap:
        raise ValueError(
            "particle counts cannot be both included and excluded: "
            f"{particle_overlap}"
        )
    groups = all_groups
    if args.only_group_id:
        only_group_ids = set(args.only_group_id)
        groups = [group for group in groups if group.group_id in only_group_ids]
    if args.exclude_group_id:
        excluded_group_ids = set(args.exclude_group_id)
        groups = [group for group in groups if group.group_id not in excluded_group_ids]
    if args.only_particles:
        only_particles = set(args.only_particles)
        groups = [group for group in groups if group.particles in only_particles]
    if args.exclude_particles:
        excluded_particles = set(args.exclude_particles)
        groups = [group for group in groups if group.particles not in excluded_particles]
    groups = groups[args.offset :: args.stride]
    if args.limit:
        groups = groups[: args.limit]
    root = PROJECT_ROOT / args.output_root / args.experiment
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    (PROJECT_ROOT / "tmp/triton").mkdir(parents=True, exist_ok=True)
    env.setdefault("TMPDIR", str(PROJECT_ROOT / "tmp"))
    env.setdefault("TRITON_CACHE_DIR", str(PROJECT_ROOT / "tmp/triton"))
    failures = 0
    for group in groups:
        output = root / f"{group.group_id}.json"
        shape_table = args.shape_table_override or SHAPES[group.model]
        if args.experiment == "compression":
            indices = _indices(group.dataset)[:4] if args.smoke else _indices(group.dataset)
            command = [sys.executable, str(PROJECT_ROOT / "benchmark/pluralgen/run_dataset_paired_real.py"), "--model", MODELS[group.model]["path"], "--algorithm", group.algorithm, "--dataset", group.dataset, "--indices", *indices, "--particles", str(group.particles), "--repeats", str(len(FORMAL_SEEDS)), "--seed", str(FORMAL_SEEDS[0]), "--seeds", *(str(seed) for seed in FORMAL_SEEDS), "--shape-table", shape_table, "--max-total-tokens", "120000" if group.model == "qwen7b" else "600000", "--retry-oom-with-capacity-horizon", "--skip-existing", "--output", str(output)]
            max_group_multiplicity = (
                args.max_group_multiplicity
                if args.max_group_multiplicity is not None
                else group.max_group_multiplicity
            )
            if max_group_multiplicity is not None:
                command.extend(
                    ["--max-group-multiplicity", str(max_group_multiplicity)]
                )
        elif args.experiment == "context":
            bucket_file = Path(args.length_bucket_root) / f"{group.dataset}.json"
            if not bucket_file.is_absolute():
                bucket_file = PROJECT_ROOT / bucket_file
            bucket = group.axis_value
            if not bucket_file.exists():
                raise FileNotFoundError(f"missing tokenizer bucket manifest: {bucket_file}")
            indices = json.loads(bucket_file.read_text())["bucket_indices"][bucket]
            if args.smoke:
                indices = indices[:4]
            command = [sys.executable, str(PROJECT_ROOT / "benchmark/pluralgen/run_dataset_paired_real.py"), "--model", MODELS[group.model]["path"], "--algorithm", group.algorithm, "--dataset", group.dataset, "--indices", *map(str, indices), "--particles", str(group.particles), "--repeats", str(len(FORMAL_SEEDS)), "--seed", str(FORMAL_SEEDS[0]), "--seeds", *(str(seed) for seed in FORMAL_SEEDS), "--shape-table", shape_table, "--max-total-tokens", "120000" if group.model == "qwen7b" else "600000", "--retry-oom-with-capacity-horizon", "--skip-existing", "--output", str(output)]
            if args.context_fixed_horizon:
                command.extend(
                    ["--horizon", str(args.context_horizon), "--fixed-horizon"]
                )
            if args.max_group_multiplicity is not None:
                command.extend(
                    [
                        "--max-group-multiplicity",
                        str(args.max_group_multiplicity),
                    ]
                )
        else:
            explicit_batch = group.particles * group.concurrency
            indices = _indices(group.dataset)[:4] if args.smoke else _indices(group.dataset)
            min_requests, min_duration, max_wall = (
                (4, 2, 30) if args.smoke else (max(200, len(indices)), 900, 0)
            )
            workload = "steady" if args.experiment == "serving_fixed" else group.axis_value
            command = [sys.executable, str(PROJECT_ROOT / "benchmark/pluralgen/run_sglang_closed_loop_real.py"), "--model", MODELS[group.model]["path"], "--algorithm", group.algorithm, "--dataset", group.dataset, "--dataset-indices", *indices, "--particles", str(group.particles), "--concurrency", str(group.concurrency), "--horizon", "32" if args.smoke else "256", "--repeats", str(len(FORMAL_SEEDS)), "--seed", str(FORMAL_SEEDS[0]), "--seeds", *(str(seed) for seed in FORMAL_SEEDS), "--workload", workload, "--arrival-rate", str(group.concurrency), "--burst-size", str(group.concurrency), "--slo-ms", "1000", "--shape-table", shape_table, "--min-completed-requests", str(min_requests), "--min-duration-seconds", str(min_duration), "--max-wall-seconds", str(max_wall), "--max-running-requests", str(2 * explicit_batch), "--cuda-graph-max-bs", str(explicit_batch), "--output", str(output)]
        print(portable_command(command))
        if args.run:
            failures += _run(
                command,
                output,
                env,
                args.experiment,
                indices,
            ) != 0
    print(json.dumps({
        "experiment": args.experiment,
        "planned": len(groups),
        "failures": failures,
        "output_root": portable_path(root),
    }, sort_keys=True))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
