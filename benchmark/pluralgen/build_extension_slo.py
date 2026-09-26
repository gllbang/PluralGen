from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sglang.srt.pluralgen.evaluation.slo import (
    DEFAULT_SLO_FACTORS,
    explicit_reference_p95,
    goodput_curve,
    validate_slo_compatibility,
)

from benchmark.pluralgen.extended_experiment_matrix import (
    dynamic_serving_groups,
    fixed_serving_groups,
)
from benchmark.pluralgen.anonymity import portable_path

REFERENCE_CONCURRENCY = 2


def _read(
    root: Path,
    family: str,
    group_id: str,
    fallback_root: Path | None = None,
) -> tuple[Path, dict]:
    path = root / family / f"{group_id}.json"
    if not path.exists() and fallback_root is not None:
        path = fallback_root / family / f"{group_id}.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def build_payload(
    root: Path,
    factors: tuple[float, ...],
    fallback_root: Path | None = None,
) -> dict:
    families: dict[tuple[str, str, str, int], dict[str, list]] = defaultdict(
        lambda: {"serving_fixed": [], "dynamic": []}
    )
    for family, groups in (
        ("serving_fixed", fixed_serving_groups()),
        ("dynamic", dynamic_serving_groups()),
    ):
        for group in groups:
            artifact, payload = _read(
                root, family, group.group_id, fallback_root=fallback_root
            )
            key = (group.model, group.algorithm, group.dataset, group.particles)
            families[key][family].append((artifact, payload))

    analyses = []
    for (model, algorithm, dataset, particles), records in sorted(families.items()):
        references = [
            item
            for item in records["serving_fixed"]
            if item[1]["concurrency"] == REFERENCE_CONCURRENCY
        ]
        if len(references) != 1:
            raise ValueError(
                "SLO family has no unique minimum-concurrency reference: "
                f"{model}/{algorithm}/{dataset}/n{particles}"
            )
        reference_artifact, reference = references[0]
        reference_p95_ms = explicit_reference_p95(
            reference, reference_concurrency=REFERENCE_CONCURRENCY
        )
        family_analyses = {}
        for serving_family, family_records in records.items():
            current = []
            for artifact, payload in sorted(
                family_records,
                key=lambda item: (
                    item[1]["concurrency"],
                    item[1].get("workload", "steady"),
                ),
            ):
                validate_slo_compatibility(reference, payload)
                current.append(
                    {
                        "artifact": portable_path(artifact),
                        "concurrency": payload["concurrency"],
                        "workload": payload.get("workload", "steady"),
                        "curves": goodput_curve(payload, reference_p95_ms, factors),
                    }
                )
            family_analyses[serving_family] = current
        analyses.append(
            {
                "model": model,
                "algorithm": algorithm,
                "dataset": dataset,
                "particles": particles,
                "reference_artifact": portable_path(reference_artifact),
                "reference_concurrency": REFERENCE_CONCURRENCY,
                "reference_explicit_p95_ms": reference_p95_ms,
                "analyses": family_analyses,
            }
        )
    return {
        "scope": "pluralgen_extension_serving_slo_goodput",
        "created_unix": time.time(),
        "reference_policy": "explicit_baseline_at_minimum_measured_concurrency",
        "reference_concurrency": REFERENCE_CONCURRENCY,
        "deadline_factors": list(factors),
        "families": analyses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/pluralgen/extensions")
    parser.add_argument(
        "--fallback-root",
        help="Read artifacts missing from --root from this directory.",
    )
    parser.add_argument(
        "--factors", type=float, nargs="+", default=list(DEFAULT_SLO_FACTORS)
    )
    parser.add_argument("--output")
    args = parser.parse_args()
    root = Path(args.root)
    fallback_root = Path(args.fallback_root) if args.fallback_root else None
    output = Path(args.output) if args.output else root / "serving_slo_goodput.json"
    payload = build_payload(root, tuple(args.factors), fallback_root=fallback_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    configurations = sum(
        len(records)
        for family in payload["families"]
        for records in family["analyses"].values()
    )
    print(
        json.dumps(
            {
                "output": portable_path(output),
                "families": len(payload["families"]),
                "configurations": configurations,
            }
        )
    )


if __name__ == "__main__":
    main()
