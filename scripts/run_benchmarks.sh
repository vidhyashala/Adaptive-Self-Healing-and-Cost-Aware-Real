#!/usr/bin/env bash
set -euo pipefail

python -m src.experiments.run_experiments \
  --config src/experiments/config/default.yaml \
  --dataset data/nab/nab_example.csv \
  --output_dir src/experiments/results

echo "Benchmark artifacts written to src/experiments/results"
