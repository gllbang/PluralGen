# PluralGen

PluralGen implements particle-state folding for SMC decoding on SGLang.

## License

Original PluralGen code is licensed under MIT. Upstream SGLang files and bundled third-party components retain the licenses recorded in [NOTICE.md](NOTICE.md) and their nested `LICENSE` files.

## Setup

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python install_pluralgen.py
```

The installer requires the pinned SGLang 0.5.17 package and applies the
PluralGen runtime overlay to the active environment. Use a fresh virtual
environment so the base SGLang installation remains reproducible.
`sglang_overlay/` contains the PluralGen modules and the required SGLang
integration files; the full upstream SGLang source tree is not vendored.

Use CUDA 12.8 and place Qwen2.5-Math-1.5B-Instruct and
Qwen2.5-Math-7B-Instruct in `models/`. Place the GSM8K, GPQA Diamond and AIME
2026 Parquet splits under `benchmark/pluralgen/datasets/`, and MATH500 at
`third_party/ASMC/data/MATH500.json`, using the paths specified in
`sglang_overlay/sglang/srt/pluralgen/evaluation/adapters.py`. The Parquet
splits are checked against pinned hashes.

## Run

```bash
export CUDA_VISIBLE_DEVICES=0
bash scripts/run_experiments.sh
bash scripts/run_motivation.sh
```

Experiment settings and shape tables are in `benchmark/pluralgen/` and `configs/`. Generated results stay under the ignored `artifacts/` directory.
