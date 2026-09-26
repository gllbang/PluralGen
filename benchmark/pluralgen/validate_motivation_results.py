from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from benchmark.pluralgen.motivation_experiment_matrix import (
    CAMPAIGN_ROOT,
    FORMAL_SEEDS,
    all_groups,
)


def main() -> None:
    args = parse_args()
    root = Path(args.campaign_root)
    errors = []
    run_rows = _read_csv(root / "run_index.csv")
    request_rows = _read_csv(root / "request_statistics.csv")
    panel_a = _read_csv(root / "figure2a.csv")
    panel_b = _read_csv(root / "figure2b.csv")
    expected = sum(group.expected_requests for group in all_groups())
    expected_configurations = len(all_groups()) * len(FORMAL_SEEDS)
    if len(run_rows) != expected:
        errors.append(f"run_index has {len(run_rows)} rows, expected {expected}")
    if len(request_rows) != expected:
        errors.append(f"request_statistics has {len(request_rows)} rows, expected {expected}")
    run_ids = [row.get("run_id") for row in run_rows]
    if len(set(run_ids)) != len(run_ids):
        errors.append("run_index contains duplicate run IDs")
    succeeded = sum(row.get("status") == "success" for row in run_rows)
    configurations = {
        (row.get("model"), row.get("algorithm"), row.get("dataset"), row.get("particles"), row.get("seed"))
        for row in run_rows
    }
    if len(configurations) != expected_configurations:
        errors.append(f"run_index has {len(configurations)} seeded configurations, expected {expected_configurations}")
    if len(panel_a) != 20:
        errors.append(f"figure2a has {len(panel_a)} points, expected 20")
    if len(panel_b) != 68:
        errors.append(f"figure2b has {len(panel_b)} points, expected 68")
    for name, rows, value_field in (
        ("figure2a", panel_a, "mean_repeated_row_fraction"),
        ("figure2b", panel_b, "mean_distinct_active_fraction"),
    ):
        for row in rows:
            value = row.get(value_field, "")
            if value and not 0 <= float(value) <= 1:
                errors.append(f"{name} contains an out-of-range mean")
            low, high = row.get("ci95_low", ""), row.get("ci95_high", "")
            if low and high and not 0 <= float(low) <= float(high) <= 1:
                errors.append(f"{name} contains an invalid confidence interval")
    incomplete_a = sum(row.get("status") != "complete" for row in panel_a)
    incomplete_b = sum(row.get("status") != "complete" for row in panel_b)
    if succeeded != expected:
        errors.append(f"only {succeeded}/{expected} request runs are valid")
    if incomplete_a:
        errors.append(f"{incomplete_a}/20 Figure 2(a) points are incomplete")
    if incomplete_b:
        errors.append(f"{incomplete_b}/68 Figure 2(b) points are incomplete")
    report = {
        "status": "complete" if not errors else "incomplete",
        "valid_requests": succeeded,
        "expected_requests": expected,
        "seeded_configurations": len(configurations),
        "figure2a_points": len(panel_a),
        "figure2b_points": len(panel_b),
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    if errors and not args.allow_incomplete:
        raise SystemExit(1)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-root", default=str(CAMPAIGN_ROOT))
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
