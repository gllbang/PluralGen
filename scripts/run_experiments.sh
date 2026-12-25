#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one GPU index}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || { echo "Use one GPU per runner" >&2; exit 1; }
mkdir -p "$PWD/tmp/triton"
export TMPDIR="$PWD/tmp"
export TRITON_CACHE_DIR="$PWD/tmp/triton"

python install_pluralgen.py --check
python benchmark/pluralgen/run_formal_matrix.py
python benchmark/pluralgen/validate_formal_matrix.py

bucket_dir="artifacts/pluralgen/extensions/length_buckets"
mkdir -p "$bucket_dir"
for dataset in gsm8k math500 gpqa aime_2026; do
  python benchmark/pluralgen/build_length_buckets.py \
    --dataset "$dataset" --output "$bucket_dir/$dataset.json"
done

for family in compression context serving_fixed dynamic; do
  python benchmark/pluralgen/run_extended_matrix.py \
    --experiment "$family" --gpu "$CUDA_VISIBLE_DEVICES" --run
done
python benchmark/pluralgen/build_extension_slo.py
python benchmark/pluralgen/validate_extensions.py
