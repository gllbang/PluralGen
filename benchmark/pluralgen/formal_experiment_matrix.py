from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.pluralgen.experiment_matrix import (
    MDH_MULTIPLICITIES,
    MDH_UNIQUE_ROWS,
    MODELS,
    mdh_points,
)
from benchmark.pluralgen.anonymity import portable_arguments, portable_path

FORMAL_ARTIFACT_ROOT = PROJECT_ROOT / "artifacts/pluralgen/formal"
DATASET_SIZES = {"gsm8k": 1319, "math500": 500, "gpqa": 198, "aime_2026": 30}
DATASET_HORIZONS = {"gsm8k": 2048, "math500": 3072, "gpqa": 2048, "aime_2026": 3072}
DATASET_MAX_PROMPT_TOKENS = {
    "gsm8k": 211,
    "math500": 814,
    "gpqa": 2800,
    "aime_2026": 375,
}
MODEL_CONTEXT_TOKENS = {"qwen15b": 4096, "qwen7b": 4096}
MODEL_E2E_TOKEN_LIMITS = {"qwen15b": 600_000, "qwen7b": 120_000}
SERVING_HORIZON = 256
SERVING_MAX_TOTAL_TOKENS = {"qwen15b": 600_000, "qwen7b": 120_000}
SHAPE_TABLES = {
    model: str(PROJECT_ROOT / "configs" / f"{model}_shape_table.json")
    for model in MODELS
}
MDH_EXPLICIT_LIMITS = {"qwen15b": 4096, "qwen7b": 2048}
FORMAL_SEEDS = (0, 1, 2)
FINAL_PARTICLES = (16, 32, 64, 128, 256)
CAPACITY_HORIZONS = (256, 512, 1024)
PERSISTENT_FOLDING_ABLATION_CONFIGS = (
    ("qwen7b", "asmc", "math500", 32),
    ("qwen7b", "asmc", "math500", 128),
    ("qwen15b", "power_smc", "aime_2026", 32),
    ("qwen15b", "power_smc", "aime_2026", 128),
)
COUNT_DENSITY_ABLATION_CONFIGS = (
    ("qwen15b", "asmc", "math500", 256),
    ("qwen15b", "power_smc", "math500", 256),
)
CUDA_GRAPH_ABLATION_CONFIGS = (
    ("qwen15b", "asmc", "math500", 32),
    ("qwen15b", "asmc", "math500", 128),
)


@dataclass(frozen=True)
class FormalGroup:
    group_id: str
    experiment: str
    config_ids: tuple[str, ...]
    command: tuple[str, ...]
    artifact: str
    expected_prompts: int | None = None
    validation_profile: str | None = None


def dataset_indices(dataset: str, *, capacity: bool = False) -> tuple[int, ...]:
    return tuple(range(DATASET_SIZES[dataset]))


def e2e_groups() -> list[FormalGroup]:
    groups = []
    for model in MODELS:
        for algorithm in ("asmc", "power_smc"):
            for dataset in DATASET_SIZES:
                for particles in FINAL_PARTICLES:
                    group_id = (
                        f"e2e__{model}__{algorithm}__{dataset}__n{particles}"
                    )
                    artifact = _artifact("end_to_end", group_id)
                    groups.append(
                        FormalGroup(
                            group_id,
                            "end_to_end",
                            tuple(
                                f"{group_id}__s{seed}" for seed in FORMAL_SEEDS
                            ),
                            tuple(
                                _paired_command(
                                    model=model,
                                    algorithm=algorithm,
                                    dataset=dataset,
                                    particles=particles,
                                    repeats=len(FORMAL_SEEDS),
                                    ablation="full",
                                    artifact=artifact,
                                )
                            ),
                            str(artifact),
                            DATASET_SIZES[dataset],
                        )
                    )
    return groups


def capacity_groups() -> list[FormalGroup]:
    groups = []
    for model in MODELS:
        for algorithm in ("asmc", "power_smc"):
            for dataset in DATASET_SIZES:
                for horizon in CAPACITY_HORIZONS:
                    for particles in FINAL_PARTICLES:
                        group_id = (
                            f"capacity__{model}__{algorithm}__{dataset}"
                            f"__n{particles}__h{horizon}"
                        )
                        artifact = _artifact("capacity", group_id)
                        indices = dataset_indices(dataset, capacity=True)
                        command = [
                            sys.executable,
                            str(
                                PROJECT_ROOT
                                / "benchmark/pluralgen/run_capacity_real.py"
                            ),
                            "--model",
                            MODELS[model]["path"],
                            "--algorithm",
                            algorithm,
                            "--dataset",
                            dataset,
                            "--dataset-indices",
                            *(str(index) for index in indices),
                            "--particles",
                            str(particles),
                            "--horizons",
                            str(horizon),
                            "--repeats",
                            str(len(FORMAL_SEEDS)),
                            "--seed",
                            "0",
                            "--seeds",
                            *(str(seed) for seed in FORMAL_SEEDS),
                            "--mem-fraction-static",
                            "0.9",
                            "--max-total-tokens",
                            "65536",
                            "--shape-table",
                            SHAPE_TABLES[model],
                            "--output",
                            str(artifact),
                        ]
                        groups.append(
                            FormalGroup(
                                group_id,
                                "capacity",
                                (group_id,),
                                tuple(command),
                                str(artifact),
                                len(indices),
                            )
                        )
    return groups


def serving_groups() -> list[FormalGroup]:
    """Serving is evaluated by the fixed and dynamic workload matrix."""
    return []


def ablation_groups() -> list[FormalGroup]:
    groups = []
    for model, algorithm, dataset, particles in PERSISTENT_FOLDING_ABLATION_CONFIGS:
        for ablation in ("full", "no_persistent_folding"):
            group_id = (
                f"ablation__{model}__{algorithm}__{dataset}"
                f"__n{particles}__{ablation}"
            )
            artifact = _artifact("ablation", group_id)
            groups.append(
                FormalGroup(
                    group_id,
                    "ablation",
                    tuple(f"{group_id}__s{seed}" for seed in FORMAL_SEEDS),
                    tuple(
                        _paired_command(
                            model=model,
                            algorithm=algorithm,
                            dataset=dataset,
                            particles=particles,
                            repeats=len(FORMAL_SEEDS),
                            ablation=ablation,
                            artifact=artifact,
                        )
                    ),
                    str(artifact),
                    DATASET_SIZES[dataset],
                    "persistent_folding",
                )
            )
    for model, algorithm, dataset, particles in COUNT_DENSITY_ABLATION_CONFIGS:
        for ablation in ("full", "no_count_density_head"):
            group_id = (
                f"ablation_count_density__{model}__{algorithm}__{dataset}"
                f"__n{particles}__{ablation}"
            )
            artifact = _artifact("ablation", group_id)
            groups.append(
                FormalGroup(
                    group_id,
                    "ablation",
                    tuple(f"{group_id}__s{seed}" for seed in FORMAL_SEEDS),
                    tuple(
                        _paired_command(
                            model=model,
                            algorithm=algorithm,
                            dataset=dataset,
                            particles=particles,
                            repeats=len(FORMAL_SEEDS),
                            ablation=ablation,
                            artifact=artifact,
                        )
                    ),
                    str(artifact),
                    DATASET_SIZES[dataset],
                    "count_density",
                )
            )
    for model, algorithm, dataset, particles in CUDA_GRAPH_ABLATION_CONFIGS:
        for ablation in ("full", "no_pluralgen_cuda_graph"):
            group_id = (
                f"ablation_cuda_graph__{model}__{algorithm}__{dataset}"
                f"__n{particles}__{ablation}"
            )
            artifact = _artifact("ablation", group_id)
            command = _paired_command(
                model=model,
                algorithm=algorithm,
                dataset=dataset,
                particles=particles,
                repeats=len(FORMAL_SEEDS),
                ablation=ablation,
                artifact=artifact,
            )
            if ablation == "no_pluralgen_cuda_graph":
                command.append("--disable-cuda-graph")
            groups.append(
                FormalGroup(
                    group_id,
                    "ablation",
                    tuple(f"{group_id}__s{seed}" for seed in FORMAL_SEEDS),
                    tuple(command),
                    str(artifact),
                    DATASET_SIZES[dataset],
                    "pluralgen_cuda_graph",
                )
            )
    return groups


def mdh_groups() -> list[FormalGroup]:
    grouped = _group_points(mdh_points(), ("model", "algorithm"))
    groups = []
    for (model, algorithm), points in grouped.items():
        group_id = f"mdh__{model}__{algorithm}"
        artifact = _artifact("mdh", group_id)
        command = [
            sys.executable,
            str(PROJECT_ROOT / "benchmark/pluralgen/run_mdh_real.py"),
            "--model",
            MODELS[model]["path"],
            "--algorithm",
            algorithm,
            "--unique-rows",
            *(str(value) for value in MDH_UNIQUE_ROWS),
            "--multiplicities",
            *(str(value) for value in MDH_MULTIPLICITIES),
            "--warmups",
            "100",
            "--repeats",
            "1000",
            "--max-explicit-logical-particles",
            str(MDH_EXPLICIT_LIMITS[model]),
            "--output",
            str(artifact),
        ]
        groups.append(
            FormalGroup(
                group_id,
                "mdh",
                tuple(point.config_id for point in points),
                tuple(command),
                str(artifact),
            )
        )
    return groups


def all_groups() -> list[FormalGroup]:
    return [
        *e2e_groups(),
        *capacity_groups(),
        *ablation_groups(),
        *mdh_groups(),
    ]


def validate_groups(groups: list[FormalGroup]) -> None:
    ids = [group.group_id for group in groups]
    config_ids = [config_id for group in groups for config_id in group.config_ids]
    if len(ids) != len(set(ids)) or len(config_ids) != len(set(config_ids)):
        raise ValueError("formal matrix contains duplicate group or configuration ids")
    for group in groups:
        command = list(group.command)
        artifact = Path(group.artifact).resolve()
        if FORMAL_ARTIFACT_ROOT.resolve() not in artifact.parents:
            raise ValueError(f"formal artifact escaped isolated root: {artifact}")
        if group.experiment in ("end_to_end", "ablation", "capacity", "serving"):
            if (
                len(
                    _values_after(command, "--indices")
                    or _values_after(command, "--dataset-indices")
                )
                != group.expected_prompts
            ):
                raise ValueError(f"{group.group_id} has incomplete prompt inventory")
        if group.experiment in ("end_to_end", "ablation", "capacity", "serving"):
            if _value(command, "--repeats") != str(len(FORMAL_SEEDS)):
                raise ValueError(
                    f"{group.group_id} must use {len(FORMAL_SEEDS)} repeat(s)"
                )
            if tuple(map(int, _values_after(command, "--seeds"))) != FORMAL_SEEDS:
                raise ValueError(f"{group.group_id} must use formal seeds {FORMAL_SEEDS}")
        if group.experiment == "serving":
            required = {
                "--warmup-requests": "10",
                "--min-completed-requests": "200",
                "--min-duration-seconds": "900",
                "--repeats": str(len(FORMAL_SEEDS)),
                "--horizon": str(SERVING_HORIZON),
            }
            if any(_value(command, flag) != value for flag, value in required.items()):
                raise ValueError(f"{group.group_id} uses shortened serving settings")
            model = _model_key(command)
            if _value(command, "--max-total-tokens") != str(
                SERVING_MAX_TOTAL_TOKENS[model]
            ):
                raise ValueError(f"{group.group_id} uses an unsafe serving KV budget")
        if group.experiment in ("end_to_end", "ablation"):
            model = _model_key(command)
            dataset = _value(command, "--dataset")
            particles = int(_value(command, "--particles"))
            budget, capped = paired_token_budget(model, dataset, particles)
            if _value(command, "--max-total-tokens") != str(budget):
                raise ValueError(f"{group.group_id} uses an unsafe paired KV budget")
            if ("--cap-horizon-to-capacity" in command) != capped:
                raise ValueError(f"{group.group_id} uses an incorrect horizon cap")
        if group.validation_profile == "count_density" and (
            _value(command, "--particles") != "256"
            or _value(command, "--ablation")
            not in ("full", "no_count_density_head")
        ):
            raise ValueError(
                f"{group.group_id} is not a strict count-density cohort"
            )
        if group.validation_profile == "pluralgen_cuda_graph":
            ablation = _value(command, "--ablation")
            disabled = "--disable-cuda-graph" in command
            if (ablation == "no_pluralgen_cuda_graph") != disabled:
                raise ValueError(
                    f"{group.group_id} has an inconsistent CUDA-graph ablation"
                )
        if group.experiment == "mdh" and (
            _value(command, "--warmups"),
            _value(command, "--repeats"),
        ) != ("100", "1000"):
            raise ValueError("formal MDH timing budget is not 100/1000")


def build_manifest() -> dict:
    groups = all_groups()
    validate_groups(groups)
    counts = defaultdict(lambda: {"groups": 0, "configurations": 0})
    for group in groups:
        counts[group.experiment]["groups"] += 1
        counts[group.experiment]["configurations"] += len(group.config_ids)
    group_rows = []
    for group in groups:
        row = asdict(group)
        row["command"] = portable_arguments(row["command"])
        row["artifact"] = portable_path(row["artifact"])
        group_rows.append(row)
    return {
        "schema": "pluralgen_formal_matrix_v1",
        "artifact_root": portable_path(FORMAL_ARTIFACT_ROOT),
        "counts": dict(counts),
        "total_groups": len(groups),
        "total_configurations": sum(len(group.config_ids) for group in groups),
        "groups": group_rows,
    }


def _paired_command(
    *,
    model: str,
    algorithm: str,
    dataset: str,
    particles: int,
    repeats: int,
    ablation: str,
    artifact: Path,
) -> list[str]:
    max_total_tokens, cap_horizon = paired_token_budget(model, dataset, particles)
    command = [
        sys.executable,
        str(PROJECT_ROOT / "benchmark/pluralgen/run_dataset_paired_real.py"),
        "--model",
        MODELS[model]["path"],
        "--algorithm",
        algorithm,
        "--dataset",
        dataset,
        "--indices",
        *(str(index) for index in dataset_indices(dataset)),
        "--particles",
        str(particles),
        "--repeats",
        str(repeats),
        "--seed",
        "0",
        "--seeds",
        *(str(seed) for seed in FORMAL_SEEDS),
        "--bootstrap-samples",
        "10000",
        "--mem-fraction-static",
        "0.9",
        "--max-total-tokens",
        str(max_total_tokens),
        "--max-running-requests",
        str(2 * particles),
        "--cuda-graph-max-bs",
        str(particles),
        "--shape-table",
        SHAPE_TABLES[model],
        "--ablation",
        ablation,
        "--skip-existing",
        "--output",
        str(artifact),
    ]
    if cap_horizon:
        command.append("--cap-horizon-to-capacity")
    return command


def paired_token_budget(model: str, dataset: str, particles: int) -> tuple[int, bool]:
    sequence_tokens = min(
        MODEL_CONTEXT_TOKENS[model],
        DATASET_MAX_PROMPT_TOKENS[dataset] + DATASET_HORIZONS[dataset],
    )
    required = particles * (sequence_tokens + 1)
    budget = max(65_536, min(required, MODEL_E2E_TOKEN_LIMITS[model]))
    return budget, required > budget


def _model_key(command: list[str]) -> str:
    path = _value(command, "--model")
    for model, spec in MODELS.items():
        if spec["path"] == path:
            return model
    raise ValueError(f"unknown formal model path: {path}")


def _group_points(points, fields):
    grouped = defaultdict(list)
    for point in points:
        grouped[tuple(getattr(point, field) for field in fields)].append(point)
    return dict(sorted(grouped.items()))


def _artifact(experiment: str, group_id: str) -> Path:
    return FORMAL_ARTIFACT_ROOT / experiment / f"{group_id}.json"


def _value(command: list[str], flag: str) -> str | None:
    return command[command.index(flag) + 1] if flag in command else None


def _values_after(command: list[str], flag: str) -> list[str]:
    if flag not in command:
        return []
    start = command.index(flag) + 1
    end = next(
        (
            index
            for index in range(start, len(command))
            if command[index].startswith("--")
        ),
        len(command),
    )
    return command[start:end]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", default=str(FORMAL_ARTIFACT_ROOT / "formal_matrix_inventory.json")
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": portable_path(output), "counts": manifest["counts"]}))


if __name__ == "__main__":
    main()
