from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

_PINNED_MATH_GRADERS = {
    "asmc": {
        "directory": "ASMC",
        "revision": "asmc-math-grader",
        "files": {
            "grader_utils/math_grader.py": "3c336cbac1fa367aa99996085e48169b699e9e87adf6206edce00d126174e692",
            "grader_utils/math_normalize.py": "013ccea8a540e49fa4461a174323eb6b149db8e93981693fc48bca0f8a859790",
        },
    },
    "power_smc": {
        "directory": "Power-SMC",
        "revision": "power-smc-math-grader",
        "files": {
            "grader_utils/math_grader.py": "d88f765a6d1afb572ab726308146a6ada38f263cdadbfcc07538d2ae374a607e",
            "grader_utils/math_normalize.py": "e894b21d5bb52a8ce8a55348eef66926696066ef88cc5a155b11373ece61080a",
        },
    },
}
ASMC_MATH_EVALUATOR_REVISION = _PINNED_MATH_GRADERS["asmc"]["revision"]
POWER_SMC_MATH_EVALUATOR_REVISION = _PINNED_MATH_GRADERS["power_smc"]["revision"]

_PINNED_DATASETS = {
    "gsm8k": {
        "path": "benchmark/pluralgen/datasets/gsm8k/main/test-00000-of-00001.parquet",
        "sha256": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
        "rows": 1319,
    },
    "gpqa_diamond": {
        "path": "benchmark/pluralgen/datasets/gpqa_diamond/test/gpqa_diamond.parquet",
        "sha256": "fdd6e95117cdf87075f56bf673a5bae4680b143bc2d29b486470810122c33f39",
        "rows": 198,
    },
    "aime_2026": {
        "path": "benchmark/pluralgen/datasets/aime_2026/data/train-00000-of-00001.parquet",
        "sha256": "d91db799651b4cc1f0734f52792a695c9cc60dac342524b3d8e5b2ff31c3e957",
        "rows": 30,
    },
}


@dataclass(frozen=True)
class BenchmarkExample:
    example_id: str
    question: str
    answer: str


def _last_boxed_content(text: str) -> str | None:
    candidates = [text.rfind("\\boxed"), text.rfind("\\fbox")]
    start = max(candidates)
    while start >= 0:
        opening = text.find("{", start)
        if opening < 0:
            return None
        depth = 0
        for index in range(opening, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    content = text[opening + 1 : index].strip()
                    if content.strip("{} "):
                        return content
                    break
        text = text[:start]
        candidates = [text.rfind("\\boxed"), text.rfind("\\fbox")]
        start = max(candidates)
    return None


def parse_reasoning_answer(text: str) -> str | None:
    """Extract the final answer with the corrected ASMC priority order."""

    if not text:
        return None
    boxed = _last_boxed_content(text)
    if boxed is not None:
        return boxed
    tail = text[-4000:]
    patterns = (
        r"Final\s*Answer\s*[:：]\s*([^\n]+)",
        r"Answer\s*[:：]\s*([^\n]+)",
        r"Therefore,?\s+the\s+answer\s+is\s*[:=]?\s*([^\n]+)",
    )
    candidates = []
    for pattern in patterns:
        candidates.extend(re.finditer(pattern, tail, flags=re.IGNORECASE))
    if candidates:
        return max(candidates, key=lambda match: match.start()).group(1).strip()
    for line in reversed(tail.splitlines()):
        value = line.strip()
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+)?", value):
            return value
    return None


def normalize_answer(answer: str | None) -> str | None:
    if answer is None:
        return None
    value = answer.strip().strip("$")
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\\!", "").replace("\\,", "")
    value = value.replace("\\tfrac", "\\frac").replace("\\dfrac", "\\frac")
    value = re.sub(r"\\text\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\s+", "", value)
    value = value.rstrip(".").lower()
    return value or None


def _numeric_value(answer: str) -> Fraction | None:
    value = answer.replace(",", "")
    latex_fraction = re.fullmatch(r"\\frac\{([+-]?\d+)\}\{(\d+)\}", value)
    if latex_fraction:
        return Fraction(int(latex_fraction.group(1)), int(latex_fraction.group(2)))
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


class DatasetAdapter:
    name: str
    max_new_tokens: int
    min_new_tokens: int = 0
    evaluator_revision: str = "pluralgen-basic-v1"

    def __init__(self, examples: list[BenchmarkExample]):
        self.examples = examples

    def format_prompt(self, example: BenchmarkExample) -> str:
        raise NotImplementedError

    def parse(self, completion: str) -> str | None:
        return parse_reasoning_answer(completion)

    def completion_answer(self, completion: str) -> str | None:
        """Return an answer only when the dataset's safe stop syntax is complete."""

        return _last_boxed_content(completion)

    def score(self, prediction: str | None, expected: str) -> bool:
        prediction_normalized = normalize_answer(prediction)
        expected_normalized = normalize_answer(expected)
        if prediction_normalized is None:
            return False
        if prediction_normalized == expected_normalized:
            return True
        prediction_number = _numeric_value(prediction_normalized)
        expected_number = _numeric_value(expected_normalized or "")
        return prediction_number is not None and prediction_number == expected_number


class Math500Adapter(DatasetAdapter):
    name = "math500"
    max_new_tokens = 3072
    evaluator_revision = ASMC_MATH_EVALUATOR_REVISION

    def __init__(self, examples: list[BenchmarkExample], project_root: Path):
        super().__init__(examples)
        self._project_root = project_root
        self._grade_answer: Callable[[str, str], bool] | None = None

    def format_prompt(self, example: BenchmarkExample) -> str:
        return (
            "Can you solve the following math problem? "
            + example.question
            + " Please reason step by step, and put your final answer within \\boxed{}."
        )

    def score(self, prediction: str | None, expected: str) -> bool:
        if prediction is None:
            return False
        if self._grade_answer is None:
            self._grade_answer = _load_pinned_math_grader(self._project_root, "asmc")
        return bool(self._grade_answer(prediction, expected))


class GSM8KAdapter(DatasetAdapter):
    name = "gsm8k"
    max_new_tokens = 2048
    evaluator_revision = POWER_SMC_MATH_EVALUATOR_REVISION

    def __init__(self, examples: list[BenchmarkExample], project_root: Path):
        super().__init__(examples)
        self._project_root = project_root
        self._grade_answer: Callable[[str, str], bool] | None = None

    def format_prompt(self, example: BenchmarkExample) -> str:
        return (
            "Can you solve the following math problem? "
            + example.question
            + " Please reason step by step, and put your final answer within \\boxed{}."
        )

    def score(self, prediction: str | None, expected: str) -> bool:
        if prediction is None:
            return False
        if self._grade_answer is None:
            self._grade_answer = _load_pinned_math_grader(
                self._project_root, "power_smc"
            )
        return bool(self._grade_answer(prediction, expected))


class GPQAAdapter(DatasetAdapter):
    name = "gpqa_diamond"
    max_new_tokens = 2048
    evaluator_revision = "power-smc-gpqa-choice"

    def format_prompt(self, example: BenchmarkExample) -> str:
        return (
            "Answer the following multiple choice question. Think step by step. "
            "The last line must be \\boxed{$LETTER}, where LETTER is A, B, C, or D.\n\n"
            + example.question
        )

    def score(self, prediction: str | None, expected: str) -> bool:
        if prediction is None:
            return False
        matches = re.findall(r"(?<![A-Z])([A-D])(?![A-Z])", prediction.upper())
        return bool(matches) and matches[-1] == expected.strip().upper()

    def completion_answer(self, completion: str) -> str | None:
        answer = _last_boxed_content(completion)
        if answer is None:
            return None
        normalized = answer.strip().strip("$").upper()
        return normalized if re.fullmatch(r"[A-D]", normalized) else None


class AIME2026Adapter(Math500Adapter):
    name = "aime_2026"
    max_new_tokens = 3072
    evaluator_revision = "aime-2026"

    def score(self, prediction: str | None, expected: str) -> bool:
        if prediction is None:
            return False
        normalized = normalize_answer(prediction)
        if normalized is None or re.fullmatch(r"\d{1,3}", normalized) is None:
            return False
        return int(normalized) == int(expected)

    def completion_answer(self, completion: str) -> str | None:
        answer = _last_boxed_content(completion)
        if answer is None:
            return None
        normalized = normalize_answer(answer)
        return (
            normalized if normalized and re.fullmatch(r"\d{1,3}", normalized) else None
        )


def _load_pinned_math_grader(
    project_root: Path, family: str
) -> Callable[[str, str], bool]:
    import hashlib

    spec = _PINNED_MATH_GRADERS[family]
    grader_root = (project_root / "third_party" / spec["directory"]).resolve()
    for relative_path, expected_hash in spec["files"].items():
        path = grader_root / relative_path
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"pinned ASMC evaluator hash mismatch for {relative_path}: "
                f"expected {expected_hash}, got {actual_hash}"
            )

    for module_name in list(sys.modules):
        if module_name != "grader_utils" and not module_name.startswith(
            "grader_utils."
        ):
            continue
        module = sys.modules[module_name]
        pinned_root = (project_root / "third_party").resolve()
        module_locations = []
        module_path = getattr(module, "__file__", None)
        if module_path is not None:
            module_locations.append(Path(module_path).resolve())
        module_locations.extend(
            Path(location).resolve()
            for location in (getattr(module, "__path__", None) or ())
        )
        if any(pinned_root not in location.parents for location in module_locations):
            raise RuntimeError(
                "refusing to replace external grader module at "
                + ", ".join(str(location) for location in module_locations)
            )
        del sys.modules[module_name]

    root_text = str(grader_root)
    sys.path.insert(0, root_text)
    try:
        from grader_utils.math_grader import grade_answer

        loaded_path = Path(sys.modules[grade_answer.__module__].__file__).resolve()
        if grader_root not in loaded_path.parents:
            raise RuntimeError(f"unexpected math evaluator loaded from {loaded_path}")
        return grade_answer
    finally:
        try:
            sys.path.remove(root_text)
        except ValueError:
            pass


def _load_pinned_parquet(project_root: Path, name: str) -> list[dict]:
    import hashlib

    from pyarrow import parquet

    spec = _PINNED_DATASETS[name]
    path = project_root / spec["path"]
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_hash != spec["sha256"]:
        raise RuntimeError(
            f"pinned {name} hash mismatch: expected {spec['sha256']}, got {actual_hash}"
        )
    rows = parquet.read_table(path).to_pylist()
    if len(rows) != spec["rows"]:
        raise RuntimeError(
            f"pinned {name} row mismatch: expected {spec['rows']}, got {len(rows)}"
        )
    return rows


def _load_local_examples(path: Path) -> list[BenchmarkExample]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        BenchmarkExample(
            example_id=str(row.get("id", index)),
            question=str(row["prompt"]),
            answer=str(row["answer"]),
        )
        for index, row in enumerate(rows)
    ]


def load_dataset_adapter(name: str, project_root: Path) -> DatasetAdapter:
    normalized = name.lower().replace("-", "_")
    if normalized == "math500":
        return Math500Adapter(
            _load_local_examples(project_root / "third_party/ASMC/data/MATH500.json"),
            project_root,
        )
    if normalized == "gsm8k":
        rows = _load_pinned_parquet(project_root, "gsm8k")
        return GSM8KAdapter(
            [
                BenchmarkExample(
                    example_id=f"gsm8k/test/{index}",
                    question=str(row["question"]),
                    answer=str(row["answer"]).split("####")[-1].strip(),
                )
                for index, row in enumerate(rows)
            ],
            project_root,
        )
    if normalized in ("gpqa", "gpqa_diamond"):
        rows = _load_pinned_parquet(project_root, "gpqa_diamond")
        return GPQAAdapter(
            [
                BenchmarkExample(
                    example_id=f"gpqa_diamond/test/{index}",
                    question=str(row["question"]),
                    answer=str(row["answer"]),
                )
                for index, row in enumerate(rows)
            ]
        )
    if normalized in ("aime2026", "aime_2026"):
        rows = _load_pinned_parquet(project_root, "aime_2026")
        return AIME2026Adapter(
            [
                BenchmarkExample(
                    example_id=f"aime_2026/{row['problem_idx']}",
                    question=str(row["problem"]),
                    answer=str(row["answer"]),
                )
                for row in rows
            ],
            project_root,
        )
    raise ValueError(f"unsupported PluralGen dataset: {name}")
