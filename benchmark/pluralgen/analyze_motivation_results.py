from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from sglang.srt.pluralgen.motivation_observer import (
    SCHEMA_VERSION as OBSERVER_SCHEMA,
)
from sglang.srt.pluralgen.motivation_observer import (
    ExactStateKey,
    event_window_statistics,
)

from benchmark.pluralgen.motivation_experiment_matrix import (
    ANALYSIS_SEED,
    BOOTSTRAP_SAMPLES,
    CAMPAIGN_ROOT,
    DATASET_SIZES,
    FORMAL_SEEDS,
    expected_runs,
)
from benchmark.pluralgen.anonymity import sanitize_metadata

REQUEST_FIELDS = (
    "run_id",
    "group_id",
    "model",
    "algorithm",
    "dataset",
    "dataset_index",
    "particles",
    "seed",
    "status",
    "failure_reason",
    "effective_horizon",
    "steps",
    "termination",
    "sum_B",
    "sum_D",
    "sum_effective_lm_head_rows",
    "repeated_row_fraction",
    "lm_head_to_transformer_row_ratio",
    "first_128_sum_B",
    "first_128_sum_D",
    "first_128_repeated_row_fraction",
    "resampling_event_count",
    "complete_window_event_count",
    "peak_active_logical_particles",
    "horizon_truncated",
    "parsed",
    "correct",
    "request_artifact",
    "raw_artifact",
)


def main() -> None:
    args = parse_args()
    root = Path(args.campaign_root)
    root.mkdir(parents=True, exist_ok=True)
    request_rows, event_rows, event_summaries = collect_requests(root)
    _write_csv(root / "request_statistics.csv", request_rows, REQUEST_FIELDS)
    _write_run_index(root, request_rows)
    _write_jsonl_gz(root / "event_statistics.jsonl.gz", event_rows)

    panel_a, panel_a_dataset, seed_check = aggregate_panel_a(request_rows)
    panel_b, panel_b_dataset = aggregate_panel_b(request_rows, event_rows)
    complete_window = aggregate_complete_windows(request_rows, event_rows, event_summaries)
    _write_csv(root / "figure2a.csv", panel_a)
    _write_csv(root / "figure2b.csv", panel_b)
    by_dataset = root / "by_dataset"
    by_dataset.mkdir(parents=True, exist_ok=True)
    _write_csv(by_dataset / "figure2a_by_dataset.csv", panel_a_dataset)
    _write_csv(by_dataset / "figure2a_n128_seed_check.csv", seed_check)
    _write_csv(by_dataset / "figure2b_by_dataset.csv", panel_b_dataset)
    _write_csv(by_dataset / "figure2b_complete_window.csv", complete_window)
    write_reports(root, request_rows, panel_a, panel_b, event_rows)
    print(
        json.dumps(
            {
                "expected_requests": len(expected_runs()),
                "successful_requests": sum(row["status"] == "success" for row in request_rows),
                "failed_or_missing_requests": sum(row["status"] != "success" for row in request_rows),
                "event_rows": len(event_rows),
                "figure2a_points": len(panel_a),
                "figure2b_points": len(panel_b),
            }
        )
    )


def collect_requests(root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    request_rows = []
    event_rows = []
    event_summaries = []
    child_cache: dict[str, dict | Exception] = {}
    for expected in expected_runs():
        row = {field: "" for field in REQUEST_FIELDS}
        row.update({key: expected[key] for key in expected if key in row})
        request_path = Path(expected["request_artifact"])
        raw_path = Path(expected["raw_artifact"])
        try:
            child = child_cache.get(str(request_path))
            if child is None:
                try:
                    child = json.loads(request_path.read_text(encoding="utf-8"))
                except Exception as error:  # noqa: BLE001 - preserve per-run failure
                    child = error
                child_cache[str(request_path)] = child
            if isinstance(child, Exception):
                raise child
            record = _find_seed_record(child, int(expected["seed"]))
            with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
                raw = json.load(handle)
            _validate_raw(raw, expected)
            epochs = raw["execution_epochs"]
            total_b = sum(int(item["effective_transformer_rows"]) for item in epochs)
            total_d = sum(int(item["distinct_complete_states"]) for item in epochs)
            total_lm_head = sum(
                int(item["effective_lm_head_rows"])
                for item in raw.get("execution_microbatches", [])
            )
            peak_active = max(
                (
                    int(item["active_logical_particles"])
                    for item in raw.get("population_snapshots", [])
                ),
                default=0,
            )
            first = sorted(epochs, key=lambda item: int(item["eval_epoch_id"]))[:128]
            first_b = sum(int(item["effective_transformer_rows"]) for item in first)
            first_d = sum(int(item["distinct_complete_states"]) for item in first)
            windows = event_window_statistics(raw)
            complete_events = {
                int(item["event_id"])
                for item in windows["events"]
                if item["complete_window"]
            }
            for item in windows["rows"]:
                event_rows.append(
                    {
                        "run_id": expected["run_id"],
                        "model": expected["model"],
                        "algorithm": expected["algorithm"],
                        "dataset": expected["dataset"],
                        "dataset_index": expected["dataset_index"],
                        "particles": expected["particles"],
                        "seed": expected["seed"],
                        **item,
                        "complete_window": int(item["event_id"]) in complete_events,
                    }
                )
            for item in windows["events"]:
                event_summaries.append(
                    {
                        "run_id": expected["run_id"],
                        "model": expected["model"],
                        "algorithm": expected["algorithm"],
                        "dataset": expected["dataset"],
                        "dataset_index": expected["dataset_index"],
                        "particles": expected["particles"],
                        "seed": expected["seed"],
                        **item,
                    }
                )
            row.update(
                status="success",
                failure_reason="",
                effective_horizon=int(child["effective_horizon"]),
                steps=int(raw["summary"]["steps"]),
                termination=raw["summary"]["termination"],
                sum_B=total_b,
                sum_D=total_d,
                sum_effective_lm_head_rows=total_lm_head,
                repeated_row_fraction=(1 - total_d / total_b if total_b else ""),
                lm_head_to_transformer_row_ratio=(
                    total_lm_head / total_b if total_b else ""
                ),
                first_128_sum_B=first_b,
                first_128_sum_D=first_d,
                first_128_repeated_row_fraction=(
                    1 - first_d / first_b if first_b else ""
                ),
                resampling_event_count=len(windows["events"]),
                complete_window_event_count=len(complete_events),
                peak_active_logical_particles=peak_active,
                horizon_truncated=(raw["summary"]["termination"] == "horizon"),
                parsed=record.get("parsed"),
                correct=record.get("correct"),
            )
        except Exception as error:  # noqa: BLE001 - one bad run must not hide coverage
            row.update(status="missing_or_invalid", failure_reason=repr(error))
        request_rows.append(row)
    return request_rows, event_rows, event_summaries


def _find_seed_record(child: dict, seed: int) -> dict:
    records = child.get("runs", {}).get("explicit", [])
    matches = [item for item in records if int(item.get("seed", -1)) == seed]
    if len(matches) != 1:
        raise ValueError(f"expected one explicit record for seed {seed}, found {len(matches)}")
    return matches[0]


def _validate_raw(raw: dict, expected: dict) -> None:
    if raw.get("schema_version") != OBSERVER_SCHEMA:
        raise ValueError("observer schema mismatch")
    metadata = raw.get("run_metadata", {})
    checks = {
        "algorithm": expected["algorithm"],
        "dataset_index": int(expected["dataset_index"]),
        "particles": int(expected["particles"]),
        "seed": int(expected["seed"]),
        "representation": "explicit",
    }
    for field, value in checks.items():
        if metadata.get(field) != value:
            raise ValueError(f"raw metadata mismatch for {field}")
    states = raw.get("state_dictionary", [])
    histories = raw.get("token_history_dictionary", [])
    if not histories or histories[0] != {
        "history_id": 0,
        "parent_history_id": None,
        "token_id": None,
    }:
        raise ValueError("token history dictionary has no canonical prompt root")
    edges = set()
    for history_id, history in enumerate(histories):
        if int(history["history_id"]) != history_id:
            raise ValueError("token history IDs are not contiguous")
        if history_id == 0:
            continue
        parent = int(history["parent_history_id"])
        edge = (parent, int(history["token_id"]))
        if parent < 0 or parent >= history_id:
            raise ValueError("token history parent is not an earlier DAG node")
        if edge in edges:
            raise ValueError("token history dictionary contains a duplicate edge")
        edges.add(edge)
    for expected_id, state in enumerate(states):
        if int(state["state_id"]) != expected_id:
            raise ValueError("state dictionary IDs are not contiguous")
        if _state_digest(raw["prompt_token_ids"], state) != state["sha256"]:
            raise ValueError(f"state dictionary digest mismatch at {expected_id}")
        if not 0 <= int(state["token_history_id"]) < len(histories):
            raise ValueError("state references an unknown token history")
    valid_ids = set(range(len(states)))
    for epoch in raw.get("execution_epochs", []):
        if int(epoch["effective_transformer_rows"]) <= 0:
            raise ValueError("decode epoch has no effective rows")
        if int(epoch["distinct_complete_states"]) > int(
            epoch["effective_transformer_rows"]
        ):
            raise ValueError("D exceeds B")
    for microbatch in raw.get("execution_microbatches", []):
        ids = [int(value) for value in microbatch["row_state_ids"]]
        if not set(ids) <= valid_ids:
            raise ValueError("execution mapping references an unknown state")
        if len(ids) != int(microbatch["effective_transformer_rows"]):
            raise ValueError("execution mapping length does not equal B")
        if len(set(ids)) != int(microbatch["distinct_complete_states"]):
            raise ValueError("execution mapping does not reproduce D")
    microbatches_by_epoch = _group(
        raw.get("execution_microbatches", []), ("eval_epoch_id",)
    )
    epochs_by_id = {
        int(item["eval_epoch_id"]): item for item in raw.get("execution_epochs", [])
    }
    if {epoch[0] for epoch in microbatches_by_epoch} != set(epochs_by_id):
        raise ValueError("execution epoch and microbatch inventories differ")
    for (epoch_id,), microbatches in microbatches_by_epoch.items():
        effective_rows = sum(
            int(item["effective_transformer_rows"]) for item in microbatches
        )
        distinct_states = len(
            {
                int(state_id)
                for item in microbatches
                for state_id in item["row_state_ids"]
            }
        )
        epoch = epochs_by_id[int(epoch_id)]
        if effective_rows != int(epoch["effective_transformer_rows"]):
            raise ValueError("microbatches do not reproduce epoch B")
        if distinct_states != int(epoch["distinct_complete_states"]):
            raise ValueError("microbatches do not reproduce epoch D")
    for snapshot in raw.get("population_snapshots", []):
        counts = {int(key): int(value) for key, value in snapshot["state_counts"].items()}
        if not set(counts) <= valid_ids:
            raise ValueError("population snapshot references an unknown state")
        active = sum(counts.values())
        unique = len(counts)
        if active != int(snapshot["active_logical_particles"]):
            raise ValueError("population counts do not reproduce N_active")
        if unique != int(snapshot["distinct_active_states"]):
            raise ValueError("population counts do not reproduce U_active")
        expected_rho = unique / active if active else None
        if expected_rho is None:
            if snapshot["rho"] is not None:
                raise ValueError("zero-active snapshot has a fabricated rho")
        elif not math.isclose(float(snapshot["rho"]), expected_rho):
            raise ValueError("population counts do not reproduce rho")


def _state_digest(prompt: list[int], state: dict) -> str:
    def field(name: str):
        item = state[name]
        return item["dtype"], tuple(item["shape"]), bytes.fromhex(item["bytes_hex"])

    key = ExactStateKey(
        token_identity=int(state["token_history_id"]),
        log_weight=field("log_weight"),
        base_loglik=field("base_loglik"),
        finished=bool(state["finished"]),
        algorithm_state=field("algorithm_state"),
        token_step=int(state["token_step"]),
        resample_epoch=int(state["resample_epoch"]),
    )
    return key.digest


def aggregate_panel_a(request_rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    valid = [row for row in request_rows if row["status"] == "success"]
    grouped = defaultdict(list)
    by_question = _group(
        valid, ("model", "algorithm", "particles", "dataset", "dataset_index")
    )
    for (model, algorithm, particles, dataset, _), rows in by_question.items():
        if len(rows) == len(FORMAL_SEEDS) and {row["seed"] for row in rows} == set(FORMAL_SEEDS):
            grouped[(model, algorithm, particles, dataset)].append(
                _mean([float(row["repeated_row_fraction"]) for row in rows])
            )
    dataset_rows = []
    for key, rows in sorted(grouped.items()):
        model, algorithm, particles, dataset = key
        values = rows
        expected = DATASET_SIZES[dataset]
        dataset_rows.append(
            {
                "model": model,
                "algorithm": algorithm,
                "particles": particles,
                "dataset": dataset,
                "mean_repeated_row_fraction": _mean(values),
                "completed_requests": len(values),
                "expected_requests": expected,
                "status": "complete" if len(values) == expected else "incomplete",
            }
        )
    points = []
    for model in ("qwen15b", "qwen7b"):
        for algorithm in ("asmc", "power_smc"):
            for particles in (16, 32, 64, 128, 256):
                strata = {
                    dataset: [
                        value
                        for value in grouped.get((model, algorithm, particles, dataset), [])
                    ]
                    for dataset in DATASET_SIZES
                }
                complete = all(
                    len(strata[dataset]) == size
                    for dataset, size in DATASET_SIZES.items()
                )
                available = [values for values in strata.values() if values]
                available_mean = _mean([_mean(values) for values in available])
                mean, low, high = (
                    _stratified_bootstrap(strata)
                    if complete
                    else (None, None, None)
                )
                points.append(
                    {
                        "model": model,
                        "algorithm": algorithm,
                        "particles": particles,
                        "mean_repeated_row_fraction": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "completed_requests": sum(map(len, strata.values())),
                        "expected_requests": sum(DATASET_SIZES.values()),
                        "status": "complete" if complete else "incomplete",
                        "available_datasets_diagnostic_mean": available_mean,
                    }
                )
    seed_check = _aggregate_simple(
        [row for row in request_rows if row["status"] == "success" and row["particles"] == 128],
        ("model", "algorithm", "dataset", "particles", "seed"),
        "repeated_row_fraction",
    )
    return points, dataset_rows, seed_check


def aggregate_panel_b(request_rows: list[dict], event_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    successful = {
        row["run_id"] for row in request_rows if row["status"] == "success" and row["particles"] == 128
    }
    rows = [row for row in event_rows if row["particles"] == 128 and row["run_id"] in successful]
    by_dataset = []
    points = []
    for model in ("qwen15b", "qwen7b"):
        for algorithm in ("asmc", "power_smc"):
            configuration_complete = sum(
                row["status"] == "success"
                and row["model"] == model
                and row["algorithm"] == algorithm
                and row["particles"] == 128
                for row in request_rows
            ) == len(FORMAL_SEEDS) * sum(DATASET_SIZES.values())
            for k in range(17):
                question_values_by_dataset = {}
                for dataset in DATASET_SIZES:
                    subset = [
                        row
                        for row in rows
                        if row["model"] == model
                        and row["algorithm"] == algorithm
                        and row["dataset"] == dataset
                        and row["k"] == k
                    ]
                    question_values, seed_runs, events = _question_seed_event_values(subset)
                    values = list(question_values.values())
                    question_values_by_dataset[dataset] = values
                    by_dataset.append(
                        {
                            "model": model,
                            "algorithm": algorithm,
                            "dataset": dataset,
                            "k": k,
                            "mean_distinct_active_fraction": _mean(values),
                            "effective_questions": len(values),
                            "expected_questions": DATASET_SIZES[dataset],
                            "effective_seed_runs": seed_runs,
                            "effective_events": events,
                            "question_coverage": len(values) / DATASET_SIZES[dataset],
                            "status": "available" if values else "unavailable",
                        }
                    )
                all_available = all(question_values_by_dataset.values())
                mean, low, high = (
                    _stratified_bootstrap(question_values_by_dataset)
                    if all_available
                    else (None, None, None)
                )
                subset = [
                    row
                    for row in rows
                    if row["model"] == model
                    and row["algorithm"] == algorithm
                    and row["k"] == k
                ]
                _, seed_runs, events = _question_seed_event_values(subset)
                points.append(
                    {
                        "model": model,
                        "algorithm": algorithm,
                        "particles": 128,
                        "k": k,
                        "mean_distinct_active_fraction": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "effective_questions": sum(map(len, question_values_by_dataset.values())),
                        "effective_seed_runs": seed_runs,
                        "effective_events": events,
                        "configuration_requests_complete": configuration_complete,
                        "datasets_with_observations": sum(bool(values) for values in question_values_by_dataset.values()),
                        "status": (
                            "complete" if configuration_complete and all_available else "incomplete"
                        ),
                        "available_datasets_diagnostic_mean": _mean(
                            [_mean(values) for values in question_values_by_dataset.values() if values]
                        ),
                    }
                )
    return points, by_dataset


def aggregate_complete_windows(request_rows, event_rows, event_summaries) -> list[dict]:
    complete_ids = {
        (row["run_id"], int(row["event_id"]))
        for row in event_summaries
        if row["complete_window"]
    }
    subset = [
        row
        for row in event_rows
        if row["particles"] == 128
        and (row["run_id"], int(row["event_id"])) in complete_ids
    ]
    output = []
    for key, rows in sorted(_group(subset, ("model", "algorithm", "dataset", "k")).items()):
        values, seed_runs, events = _question_seed_event_values(rows)
        output.append(
            {
                "model": key[0],
                "algorithm": key[1],
                "dataset": key[2],
                "k": key[3],
                "mean_distinct_active_fraction": _mean(list(values.values())),
                "effective_questions": len(values),
                "effective_seed_runs": seed_runs,
                "effective_events": events,
            }
        )
    return output


def _question_seed_event_values(rows: list[dict]) -> tuple[dict, int, int]:
    by_seed = _group(rows, ("dataset", "dataset_index", "seed"))
    seed_means = {key: _mean([float(row["rho"]) for row in items]) for key, items in by_seed.items()}
    by_question: dict[tuple[str, int], list[float]] = defaultdict(list)
    for (dataset, dataset_index, _seed), value in seed_means.items():
        by_question[(str(dataset), int(dataset_index))].append(value)
    return (
        {key: _mean(values) for key, values in by_question.items()},
        len(by_seed),
        len({(row["run_id"], row["event_id"]) for row in rows}),
    )


def _stratified_bootstrap(strata: dict[str, list[float]]) -> tuple[float, float, float]:
    if not strata or any(not values for values in strata.values()):
        return None, None, None
    observed = _mean([_mean(values) for values in strata.values()])
    dataset_samples = []
    for dataset in DATASET_SIZES:
        values = np.asarray(strata[dataset], dtype=np.float64)
        seed_bytes = hashlib.sha256(f"{ANALYSIS_SEED}:{dataset}:{len(values)}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
        indices = rng.integers(0, len(values), size=(BOOTSTRAP_SAMPLES, len(values)))
        dataset_samples.append(values[indices].mean(axis=1))
    samples = np.stack(dataset_samples).mean(axis=0)
    low, high = np.quantile(samples, (0.025, 0.975))
    return observed, float(low), float(high)


def _aggregate_simple(rows: list[dict], keys: tuple[str, ...], value: str) -> list[dict]:
    output = []
    for key, items in sorted(_group(rows, keys).items()):
        output.append(
            {
                **dict(zip(keys, key, strict=True)),
                f"mean_{value}": _mean([float(item[value]) for item in items]),
                "requests": len(items),
            }
        )
    return output


def _group(rows: Iterable[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    result: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return dict(result)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _write_run_index(root: Path, request_rows: list[dict]) -> None:
    rows = []
    for row in request_rows:
        rows.append(
            {
                "run_id": row["run_id"],
                "group_id": row["group_id"],
                "model": row["model"],
                "algorithm": row["algorithm"],
                "dataset": row["dataset"],
                "dataset_index": row["dataset_index"],
                "particles": row["particles"],
                "seed": row["seed"],
                "attempt": 1,
                "status": row["status"],
                "effective_horizon": row["effective_horizon"],
                "request_artifact": row["request_artifact"],
                "raw_artifact": row["raw_artifact"],
                "failure_reason": row["failure_reason"],
            }
        )
    _write_csv(root / "run_index.csv", rows)


def write_reports(root: Path, request_rows, panel_a, panel_b, event_rows) -> None:
    success = sum(row["status"] == "success" for row in request_rows)
    failures = len(request_rows) - success
    complete_a = sum(row["status"] == "complete" for row in panel_a)
    complete_b = sum(row["status"] == "complete" for row in panel_b)
    validation = f"""# Motivation experiment validation report

- Expected seeded configurations: {len(FORMAL_SEEDS) * 80}.
- Expected request runs: {len(expected_runs())}.
- Valid request runs: {success}.
- Missing or invalid request runs: {failures}.
- Complete Figure 2(a) points: {complete_a}/20.
- Complete Figure 2(b) points: {complete_b}/68.
- Valid event observations: {len(event_rows)}.
- State dictionaries are checked by recomputing every exact-state SHA-256 digest.
- Every execution mapping is checked to reproduce B and D; every population snapshot is checked to reproduce N_active, U_active and rho.
- Missing runs and missing event observations are never filled with zero.

Overall status: **{'complete' if failures == 0 and complete_a == 20 and complete_b == 68 else 'incomplete'}**.
"""
    (root / "validation_report.md").write_text(validation, encoding="utf-8")
    report = f"""# Motivation results

- Valid requests: {success}/{len(expected_runs())}
- Figure 2(a) points: {complete_a}/20
- Figure 2(b) points: {complete_b}/68
- Event observations: {len(event_rows)}

The numerical results and confidence intervals are in `figure2a.csv` and `figure2b.csv`.
"""
    (root / "experiment_report.md").write_text(report, encoding="utf-8")


def _fmt(value: float) -> str:
    return f"{100 * value:.2f}%"


def _write_csv(path: Path, rows: list[dict], fields: Iterable[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(fields or (rows[0].keys() if rows else ()))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(sanitize_metadata(rows))
    temporary.replace(path)


def _write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        for row in sanitize_metadata(rows):
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-root", default=str(CAMPAIGN_ROOT))
    return parser.parse_args()


if __name__ == "__main__":
    main()
