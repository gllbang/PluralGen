from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS = {
    "qwen15b": {"path": str(PROJECT_ROOT / "models/Qwen2.5-Math-1.5B-Instruct")},
    "qwen7b": {"path": str(PROJECT_ROOT / "models/Qwen2.5-Math-7B-Instruct")},
}
DATASETS = ("gsm8k", "math500", "gpqa", "aime_2026")
ALGORITHMS = ("asmc", "power_smc")
MDH_UNIQUE_ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
MDH_MULTIPLICITIES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


@dataclass(frozen=True)
class MatrixPoint:
    experiment: str
    config_id: str
    model: str
    algorithm: str
    particles: int
    unique_rows: int
    multiplicity: int
    components: int


def mdh_points() -> list[MatrixPoint]:
    return [
        MatrixPoint(
            experiment="mdh",
            config_id=f"mdh__{model}__{algorithm}__u{rows}__m{multiplicity}",
            model=model,
            algorithm=algorithm,
            particles=rows * multiplicity,
            unique_rows=rows,
            multiplicity=multiplicity,
            components=2 if algorithm == "asmc" else 1,
        )
        for model in MODELS
        for algorithm in ALGORITHMS
        for rows in MDH_UNIQUE_ROWS
        for multiplicity in MDH_MULTIPLICITIES
    ]
