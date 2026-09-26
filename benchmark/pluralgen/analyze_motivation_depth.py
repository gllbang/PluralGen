from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from benchmark.pluralgen.motivation_experiment_matrix import (
    ALGORITHMS,
    CAMPAIGN_ROOT,
    DATASET_SIZES,
    MODELS,
    PARTICLES,
)

REQUEST_FIELDS = (
    "model",
    "algorithm",
    "dataset",
    "particles",
    "status",
    "repeated_row_fraction",
    "sum_B",
    "sum_D",
    "sum_effective_lm_head_rows",
    "lm_head_to_transformer_row_ratio",
    "steps",
    "termination",
    "resampling_event_count",
    "peak_active_logical_particles",
)


def main() -> None:
    args = parse_args()
    root = Path(args.campaign_root)
    request_rows = read_csv(root / "request_statistics.csv")
    event_rows = read_jsonl_gz(root / "event_statistics.jsonl.gz")
    request_summary = summarize_requests(request_rows)
    event_summary = summarize_events(event_rows)
    write_csv(root / "motivation_depth_request_summary.csv", request_summary)
    write_csv(root / "motivation_depth_event_summary.csv", event_summary)
    write_report(
        root / "motivation_depth_report.md",
        request_rows,
        event_rows,
        request_summary,
        event_summary,
    )
    print(
        {
            "request_summary_rows": len(request_summary),
            "event_summary_rows": len(event_summary),
            "valid_requests": sum(row.get("status") == "success" for row in request_rows),
        }
    )


def summarize_requests(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str, int], list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("status") == "success":
            groups[
                (row["model"], row["algorithm"], row["dataset"], int(row["particles"]))
            ].append(row)
    output = []
    for key, items in sorted(groups.items()):
        values = [float(row["repeated_row_fraction"]) for row in items]
        lm_ratios = [
            float(row["lm_head_to_transformer_row_ratio"])
            for row in items
            if row.get("lm_head_to_transformer_row_ratio", "") != ""
        ]
        horizons = [row.get("termination") == "horizon" for row in items]
        output.append(
            {
                "model": key[0],
                "algorithm": key[1],
                "dataset": key[2],
                "particles": key[3],
                "requests": len(items),
                "repeated_row_mean": mean(values),
                "repeated_row_median": quantile(values, 0.50),
                "repeated_row_p10": quantile(values, 0.10),
                "repeated_row_p25": quantile(values, 0.25),
                "repeated_row_p75": quantile(values, 0.75),
                "repeated_row_p90": quantile(values, 0.90),
                "repeated_row_min": min(values),
                "repeated_row_max": max(values),
                "mean_B": mean([int(row["sum_B"]) for row in items]),
                "mean_D": mean([int(row["sum_D"]) for row in items]),
                "mean_lm_head_rows": mean(
                    [int(row["sum_effective_lm_head_rows"]) for row in items]
                ),
                "mean_lm_head_to_transformer_ratio": mean(lm_ratios),
                "horizon_termination_fraction": mean(horizons),
                "mean_steps": mean([int(row["steps"]) for row in items]),
                "mean_resampling_events": mean(
                    [int(row["resampling_event_count"]) for row in items]
                ),
                "mean_peak_active_particles": mean(
                    [int(row["peak_active_logical_particles"]) for row in items]
                ),
            }
        )
    return output


def summarize_events(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str, int, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[
            (
                row["model"],
                row["algorithm"],
                row["dataset"],
                int(row["particles"]),
                int(row["k"]),
            )
        ].append(row)
    output = []
    for key, items in sorted(groups.items()):
        values = [float(row["rho"]) for row in items]
        complete = sum(
            str(row.get("complete_window", "0")) in ("1", "True")
            for row in items
        )
        output.append(
            {
                "model": key[0],
                "algorithm": key[1],
                "dataset": key[2],
                "particles": key[3],
                "k": key[4],
                "observations": len(items),
                "distinct_active_fraction_mean": mean(values),
                "distinct_active_fraction_median": quantile(values, 0.50),
                "distinct_active_fraction_p25": quantile(values, 0.25),
                "distinct_active_fraction_p75": quantile(values, 0.75),
                "distinct_active_fraction_min": min(values),
                "distinct_active_fraction_max": max(values),
                "complete_window_observation_fraction": complete / len(items),
                "questions": len({(row["dataset"], row["dataset_index"]) for row in items}),
                "seed_runs": len(
                    {(row["dataset"], row["dataset_index"], row["seed"]) for row in items}
                ),
                "events": len({(row["run_id"], row["event_id"]) for row in items}),
            }
        )
    return output


def write_report(
    path: Path,
    requests: list[dict],
    events: list[dict],
    request_summary: list[dict],
    event_summary: list[dict],
) -> None:
    valid = [row for row in requests if row.get("status") == "success"]
    horizon = sum(row.get("termination") == "horizon" for row in valid)
    expected_request_strata = {
        (model, algorithm, dataset, particles)
        for model in MODELS
        for algorithm in ALGORITHMS
        for dataset in DATASET_SIZES
        for particles in PARTICLES
    }
    observed_request_strata = {
        (row["model"], row["algorithm"], row["dataset"], int(row["particles"]))
        for row in valid
    }
    missing_request_strata = sorted(expected_request_strata - observed_request_strata)
    event_k_coverage: dict[int, tuple[int, int]] = {}
    for k in range(17):
        observed = sum(int(row["k"]) == k for row in events)
        strata = sum(
            1
            for row in events
            if int(row["k"]) == k and bool(row.get("complete_window", False))
        )
        event_k_coverage[k] = (observed, strata)
    lines = [
        "# Motivation depth and breadth audit",
        "",
        "This report is derived only from the validated request and event tables; it does not alter primary Figure 2 aggregation.",
        "",
        f"- Valid request runs: {len(valid)} / {len(requests)}.",
        f"- Valid event observations: {len(events)}.",
        (
            f"- Horizon-terminated valid requests: {horizon} "
            f"({horizon / len(valid):.2%})"
            if valid
            else "- Horizon-terminated valid requests: unavailable."
        ),
        f"- Request strata emitted: {len(request_summary)}.",
        f"- Event strata emitted: {len(event_summary)}.",
        (
            f"- Request strata covered: {len(observed_request_strata)} / "
            f"{len(expected_request_strata)}."
        ),
        (
            "- Missing request strata: "
            + (
                ", ".join(
                    f"{model}/{algorithm}/{dataset}/N{particles}"
                    for model, algorithm, dataset, particles in missing_request_strata
                )
                if missing_request_strata
                else "none"
            )
            + "."
        ),
        "- Event observation coverage by k (observations; complete-window rows): "
        + "; ".join(
            f"k={k}: {observations}; {complete}"
            for k, (observations, complete) in event_k_coverage.items()
        )
        + ".",
        "",
        "## How to use the additional evidence",
        "",
        "- Request medians and quantiles show whether repeated-row opportunity is broad or driven by a few outliers.",
        "- Horizon termination is reported separately because a capacity or length cap can change the amount of observed trajectory.",
        "- LM-head rows are independent accounting; they must not be inferred from Transformer rows.",
        "- Event quantiles and complete-window fractions show both persistence magnitude and observation coverage.",
        "- These diagnostics are supplementary. The primary curves still use the preregistered task/question and bootstrap aggregation.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_jsonl_gz(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def mean(values: list[float | int | bool]) -> float | None:
    return sum(values) / len(values) if values else None


def quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-root", default=str(CAMPAIGN_ROOT))
    return parser.parse_args()


if __name__ == "__main__":
    main()
