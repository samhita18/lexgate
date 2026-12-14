#!/usr/bin/env bash
# Reproduce every number in results/ from the raw IL-TUR LSI parquet files in data/.
# CPU only. About 20 minutes on 2 cores (most of it is training 100 logistic regressions).
set -euo pipefail
cd "$(dirname "$0")"
for f in train dev test statutes; do
  [ -f "data/$f-00000-of-00001.parquet" ] || { echo "missing data/$f-00000-of-00001.parquet (see README: Data)"; exit 1; }
done
python src/baselines.py
python src/train_linear.py
python src/evidence.py
python src/reliability.py linear
python src/evaluate.py
python -m pytest -q tests
