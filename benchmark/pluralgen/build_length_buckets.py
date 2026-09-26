"""Create deterministic short/medium/long prompt index manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sglang.srt.pluralgen.evaluation.adapters import load_dataset_adapter
from benchmark.pluralgen.anonymity import portable_path
from benchmark.pluralgen.experiment_matrix import MODELS
from benchmark.pluralgen.formal_experiment_matrix import DATASET_SIZES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("gsm8k", "math500", "gpqa", "aime_2026"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", choices=tuple(MODELS), default="qwen15b")
    parser.add_argument("--short-quantile", type=float, default=1 / 3)
    parser.add_argument("--long-quantile", type=float, default=2 / 3)
    args = parser.parse_args()
    if not 0 < args.short_quantile < args.long_quantile < 1:
        raise ValueError("quantiles must satisfy 0 < short < long < 1")
    adapter = load_dataset_adapter(args.dataset, PROJECT_ROOT)
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODELS[args.model]["path"], local_files_only=True)
    except Exception as error:
        raise RuntimeError("the pinned model tokenizer is required for length buckets") from error
    sample_size = DATASET_SIZES[args.dataset]
    if len(adapter.examples) != sample_size:
        raise ValueError(f"unexpected {args.dataset} dataset size: {len(adapter.examples)}")
    rows = []
    for index, example in enumerate(adapter.examples[:sample_size]):
        prompt = adapter.format_prompt(example)
        rows.append({"index": index, "tokens": len(tokenizer.encode(prompt, add_special_tokens=False)), "sha256": hashlib.sha256(prompt.encode()).hexdigest()})
    rows.sort(key=lambda row: (row["tokens"], row["index"]))
    n = len(rows)
    short_end = max(1, min(n, int(n * args.short_quantile)))
    long_start = min(n - 1, max(0, int(n * args.long_quantile)))
    buckets = {
        "short": [row["index"] for row in rows[:short_end]],
        "medium": [row["index"] for row in rows[short_end:long_start]],
        "long": [row["index"] for row in rows[long_start:]],
    }
    if any(not values for values in buckets.values()):
        raise ValueError("prompt buckets must all be non-empty")
    payload = {
        "schema": "pluralgen_prompt_buckets_v1",
        "dataset": args.dataset,
        "token_measure": "transformers_tokenizer_add_special_tokens_false",
        "tokenizer_model": portable_path(MODELS[args.model]["path"]),
        "quantiles": {"short_end": args.short_quantile, "long_start": args.long_quantile},
        "bucket_indices": buckets,
        "bucket_sizes": {key: len(value) for key, value in buckets.items()},
        "sorted_prompt_lengths": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": portable_path(output), "bucket_sizes": payload["bucket_sizes"]}, sort_keys=True))


if __name__ == "__main__":
    main()
