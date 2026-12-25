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
for model in qwen15b qwen7b; do
  python benchmark/pluralgen/run_motivation_model_campaign.py --model-key "$model"
done
python benchmark/pluralgen/analyze_motivation_results.py
python benchmark/pluralgen/validate_motivation_results.py
python benchmark/pluralgen/analyze_motivation_depth.py
