from __future__ import annotations

import csv
import fcntl
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import sys

from benchmark.pluralgen.experiment_matrix import MODELS as MODEL_PATHS
from benchmark.pluralgen.formal_experiment_matrix import DATASET_SIZES, FORMAL_SEEDS
from benchmark.pluralgen.anonymity import portable_path, sanitize_metadata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_ROOT = PROJECT_ROOT / "artifacts/pluralgen/motivation"

MODELS = {
    "qwen15b": {
        "path": MODEL_PATHS["qwen15b"]["path"],
        "max_total_tokens": 600_000,
        "shape_table": str(PROJECT_ROOT / "configs/qwen15b_shape_table.json"),
    },
    "qwen7b": {
        "path": MODEL_PATHS["qwen7b"]["path"],
        "max_total_tokens": 120_000,
        "shape_table": str(PROJECT_ROOT / "configs/qwen7b_shape_table.json"),
    },
}
ALGORITHMS = ("asmc", "power_smc")
DATASET_HORIZONS = {"gsm8k": 2048, "math500": 3072, "gpqa": 2048, "aime_2026": 3072}
DATASET_MAX_PROMPT_TOKENS = {
    "gsm8k": 211,
    "math500": 814,
    "gpqa": 2800,
    "aime_2026": 375,
}
MODEL_CONTEXT_TOKENS = {"qwen15b": 4096, "qwen7b": 4096}
PARTICLES = (16, 32, 64, 128, 256)
PRIMARY_SEED = FORMAL_SEEDS[0]
ANALYSIS_SEED = 2027
BOOTSTRAP_SAMPLES = 10_000
SCHEMA_VERSION = "pluralgen-motivation-campaign-v1"


@dataclass(frozen=True)
class MotivationGroup:
    group_id: str
    model: str
    algorithm: str
    dataset: str
    particles: int
    seeds: tuple[int, ...]
    expected_requests: int
    output: str
    output_dir: str
    raw_dir: str
    command: tuple[str, ...]


def seeds_for_particles(particles: int) -> tuple[int, ...]:
    return FORMAL_SEEDS


def token_budget(model: str, dataset: str, particles: int) -> tuple[int, bool]:
    sequence_tokens = min(
        MODEL_CONTEXT_TOKENS[model],
        DATASET_MAX_PROMPT_TOKENS[dataset] + DATASET_HORIZONS[dataset],
    )
    required = particles * (sequence_tokens + 1)
    limit = int(MODELS[model]["max_total_tokens"])
    return max(65_536, min(required, limit)), required > limit


def all_groups() -> list[MotivationGroup]:
    groups = []
    particle_order = (128, 16, 32, 64, 256)
    for model in MODELS:
        for algorithm in ALGORITHMS:
            for dataset, samples in DATASET_SIZES.items():
                for particles in particle_order:
                    seeds = seeds_for_particles(particles)
                    group_id = (
                        f"motivation__{model}__{algorithm}__{dataset}__n{particles}"
                    )
                    output = CAMPAIGN_ROOT / "manifests" / f"{group_id}.json"
                    output_dir = CAMPAIGN_ROOT / "requests" / group_id
                    raw_dir = CAMPAIGN_ROOT / "raw" / group_id
                    budget, cap_horizon = token_budget(model, dataset, particles)
                    command = [
                        sys.executable,
                        str(
                            PROJECT_ROOT
                            / "benchmark/pluralgen/run_sglang_cached_real.py"
                        ),
                        "--model",
                        str(MODELS[model]["path"]),
                        "--algorithm",
                        algorithm,
                        "--dataset",
                        dataset,
                        "--dataset-indices",
                        *(str(index) for index in range(samples)),
                        "--particles",
                        str(particles),
                        "--repeats",
                        str(len(seeds)),
                        "--seed",
                        str(PRIMARY_SEED),
                        "--seeds",
                        *(str(seed) for seed in seeds),
                        "--representations",
                        "explicit",
                        "--mem-fraction-static",
                        "0.9",
                        "--max-total-tokens",
                        str(budget),
                        "--max-running-requests",
                        str(2 * particles),
                        "--cuda-graph-max-bs",
                        str(particles),
                        "--shape-table",
                        str(MODELS[model]["shape_table"]),
                        "--disable-nvml",
                        "--per-step-trajectory-digest",
                        "--motivation-observer-dir",
                        str(raw_dir),
                        "--output-dir",
                        str(output_dir),
                        "--skip-existing",
                        "--output",
                        str(output),
                    ]
                    if cap_horizon:
                        command.append("--cap-horizon-to-capacity")
                    groups.append(
                        MotivationGroup(
                            group_id=group_id,
                            model=model,
                            algorithm=algorithm,
                            dataset=dataset,
                            particles=particles,
                            seeds=seeds,
                            expected_requests=samples * len(seeds),
                            output=str(output),
                            output_dir=str(output_dir),
                            raw_dir=str(raw_dir),
                            command=tuple(command),
                        )
                    )
    particle_rank = {value: index for index, value in enumerate((128, 16, 32, 64, 256))}
    groups.sort(
        key=lambda group: (
            particle_rank[group.particles],
            group.model,
            group.algorithm,
            group.dataset,
        )
    )
    validate_groups(groups)
    return groups


def validate_groups(groups: list[MotivationGroup]) -> None:
    if len(groups) != 80:
        raise ValueError(f"expected 80 configuration groups, found {len(groups)}")
    if len({group.group_id for group in groups}) != len(groups):
        raise ValueError("motivation group IDs are not unique")
    expected_requests = sum(group.expected_requests for group in groups)
    expected_total = len(MODELS) * len(ALGORITHMS) * len(PARTICLES) * sum(DATASET_SIZES.values()) * len(FORMAL_SEEDS)
    if expected_requests != expected_total:
        raise ValueError(f"expected {expected_total} requests, found {expected_requests}")
    config_count = sum(len(group.seeds) for group in groups)
    if config_count != 80 * len(FORMAL_SEEDS):
        raise ValueError(f"expected {80 * len(FORMAL_SEEDS)} seeded configurations, found {config_count}")


def expected_runs(groups: list[MotivationGroup] | None = None) -> list[dict]:
    rows = []
    for group in groups or all_groups():
        for seed in group.seeds:
            for dataset_index in range(DATASET_SIZES[group.dataset]):
                run_id = (
                    f"{group.model}__{group.algorithm}__{group.dataset}"
                    f"__n{group.particles}__s{seed}__i{dataset_index:04d}"
                )
                rows.append(
                    {
                        "run_id": run_id,
                        "group_id": group.group_id,
                        "model": group.model,
                        "algorithm": group.algorithm,
                        "dataset": group.dataset,
                        "dataset_index": dataset_index,
                        "particles": group.particles,
                        "seed": seed,
                        "attempt": 1,
                        "status": "pending",
                        "effective_horizon": "",
                        "request_artifact": str(
                            Path(group.output_dir) / f"index_{dataset_index:04d}.json"
                        ),
                        "raw_artifact": str(
                            Path(group.raw_dir)
                            / f"index_{dataset_index:04d}__seed_{seed}.json.gz"
                        ),
                        "failure_reason": "",
                    }
                )
    return rows


def write_run_index(rows: list[dict], path: Path | None = None) -> None:
    target = path or CAMPAIGN_ROOT / "run_index.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sanitize_metadata(rows))
    temporary.replace(target)


def write_campaign_metadata() -> None:
    CAMPAIGN_ROOT.mkdir(parents=True, exist_ok=True)
    with (CAMPAIGN_ROOT / ".metadata.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        groups = all_groups()
        write_run_index(expected_runs(groups))
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "created_unix": time.time(),
            "models": MODELS,
            "algorithms": list(ALGORITHMS),
            "datasets": DATASET_SIZES,
            "particles": list(PARTICLES),
            "primary_seed": PRIMARY_SEED,
            "seeds": list(FORMAL_SEEDS),
            "analysis_seed": ANALYSIS_SEED,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "seeded_configurations": len(groups) * len(FORMAL_SEEDS),
            "configuration_groups": len(groups),
            "expected_requests": sum(group.expected_requests for group in groups),
            "groups": [asdict(group) for group in groups],
        }
        _write_json(CAMPAIGN_ROOT / "manifest.json", sanitize_metadata(manifest))
        _write_json(CAMPAIGN_ROOT / "state_key_contract.json", state_key_contract())


def state_key_contract() -> dict:
    return {
        "schema_version": "pluralgen-exact-state-key-v1",
        "comparison": "exact; no floating-point tolerance",
        "tensor_encoding": "dtype + shape + contiguous native-endian bytes",
        "token_history_encoding": "exact prefix DAG keyed by (parent_history_id, token_id); history 0 is the fixed prompt",
        "fields": [
            {"name": "token_ids", "source": "fixed prompt + Req.output_ids"},
            {"name": "log_weight", "source": "FoldedParticleBatch.log_weight"},
            {"name": "base_loglik", "source": "FoldedParticleBatch.base_loglik"},
            {"name": "finished", "source": "FoldedParticleBatch.finished"},
            {"name": "algorithm_state", "source": "FoldedParticleBatch.algorithm_state"},
            {"name": "token_step", "source": "FoldedParticleBatch.token_step"},
            {"name": "resample_epoch", "source": "FoldedParticleBatch.resample_epoch"},
        ],
        "excluded_identity_fields": [
            "logical_slot_id",
            "request_row_id",
            "ancestor_index",
            "KV_handle",
            "physical_row_id",
            "group_id",
            "RNG_slot",
        ],
        "phases": {
            "decode_execution": "immediately before ForwardBatch.init_new; prefill excluded",
            "post_token_pre_resample": "after token/weight/termination update, before ESS resampling",
            "post_resample": "after systematic resampling and state reset, before next proposal",
        },
    }


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    write_campaign_metadata()
    print(
        json.dumps(
            {
                "campaign_root": portable_path(CAMPAIGN_ROOT),
                "groups": len(all_groups()),
                "runs": len(expected_runs()),
            }
        )
    )
