"""Robustness and serving experiments."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.pluralgen.formal_experiment_matrix import DATASET_SIZES, MODELS

E2E_PARTICLES = {
    "qwen15b": (16, 32, 64, 128, 256),
    "qwen7b": (16, 32, 64, 128, 256),
}
COMPRESSION_PARTICLES = (64, 256)
COMPRESSION_LEVELS = (("cap4", 4), ("full", None))
SERVING_N = (32, 128)
SERVING_CONCURRENCY = (2, 4, 8, 16)
LENGTH_BUCKETS = ("short", "medium", "long")
LENGTH_BUCKET_SIZES = {
    dataset: {
        "short": size // 3,
        "medium": (2 * size // 3) - (size // 3),
        "long": size - (2 * size // 3),
    }
    for dataset, size in DATASET_SIZES.items()
}
DYNAMIC_WORKLOADS = ("steady", "burst", "poisson")


@dataclass(frozen=True)
class ExtensionGroup:
    experiment: str
    group_id: str
    model: str
    algorithm: str
    dataset: str
    axis: str
    axis_value: str
    particles: int | None = None
    concurrency: int | None = None
    expected_prompts: int | None = None
    max_group_multiplicity: int | None = None


def compression_groups() -> list[ExtensionGroup]:
    """Physical-folding strength sweep."""
    groups: list[ExtensionGroup] = []
    for model in MODELS:
        for algorithm in ("asmc", "power_smc"):
            for dataset, expected_prompts in DATASET_SIZES.items():
                for particles in COMPRESSION_PARTICLES:
                    for level, max_multiplicity in COMPRESSION_LEVELS:
                        groups.append(
                            ExtensionGroup(
                                "compression_sensitivity",
                                f"compression__{model}__{algorithm}__{dataset}"
                                f"__n{particles}__{level}",
                                model,
                                algorithm,
                                dataset,
                                "max_group_multiplicity",
                                level,
                                particles=particles,
                                expected_prompts=expected_prompts,
                                max_group_multiplicity=max_multiplicity,
                            )
                        )
    return groups


def length_groups() -> list[ExtensionGroup]:
    """Three prompt-length buckets over the end-to-end grid."""
    groups: list[ExtensionGroup] = []
    for model in MODELS:
        for algorithm in ("asmc", "power_smc"):
            for dataset in DATASET_SIZES:
                for particles in E2E_PARTICLES[model]:
                    for bucket in LENGTH_BUCKETS:
                        groups.append(
                            ExtensionGroup(
                                "context_length",
                                f"length__{model}__{algorithm}__{dataset}"
                                f"__n{particles}__{bucket}",
                                model,
                                algorithm,
                                dataset,
                                "length_bucket",
                                bucket,
                                particles=particles,
                                expected_prompts=LENGTH_BUCKET_SIZES[dataset][bucket],
                            )
                        )
    return groups


def dynamic_serving_groups() -> list[ExtensionGroup]:
    """Steady, burst, and Poisson arrival modes over the serving grid."""
    groups: list[ExtensionGroup] = []
    for model in MODELS:
        for algorithm in ("asmc", "power_smc"):
            for dataset, expected_prompts in DATASET_SIZES.items():
                for particles in SERVING_N:
                    for concurrency in SERVING_CONCURRENCY:
                        for workload in DYNAMIC_WORKLOADS:
                            groups.append(
                                ExtensionGroup(
                                    "dynamic_serving",
                                    f"dynamic__{model}__{algorithm}__{dataset}"
                                    f"__n{particles}__c{concurrency}__{workload}",
                                    model,
                                    algorithm,
                                    dataset,
                                    "workload",
                                    workload,
                                    particles=particles,
                                    concurrency=concurrency,
                                    expected_prompts=expected_prompts,
                                )
                            )
    return groups


def fixed_serving_groups() -> list[ExtensionGroup]:
    groups: list[ExtensionGroup] = []
    for model in MODELS:
        for algorithm in ("asmc", "power_smc"):
            for dataset, expected_prompts in DATASET_SIZES.items():
                for particles in SERVING_N:
                    for concurrency in SERVING_CONCURRENCY:
                        groups.append(
                            ExtensionGroup(
                                "serving_fixed",
                                f"serving_fixed__{model}__{algorithm}__{dataset}"
                                f"__n{particles}__c{concurrency}",
                                model,
                                algorithm,
                                dataset,
                                "concurrency",
                                str(concurrency),
                                particles=particles,
                                concurrency=concurrency,
                                expected_prompts=expected_prompts,
                            )
                        )
    return groups


def all_extension_groups() -> list[ExtensionGroup]:
    return compression_groups() + length_groups() + fixed_serving_groups() + dynamic_serving_groups()


if __name__ == "__main__":
    groups = all_extension_groups()
    print({name: sum(g.experiment == name for g in groups) for name in {
        g.experiment for g in groups
    }})
