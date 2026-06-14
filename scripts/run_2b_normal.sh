#!/usr/bin/env bash
# Run Qwen2-VL-2B with direct (normal) inference.
set -euo pipefail
cd "$(dirname "$0")/.."

python src/run_experiment.py \
  --config configs/pilot_scienceqa.yaml \
  --model_config configs/qwen2vl_2b.yaml \
  --method normal \
  --output outputs/raw_generations/2b_normal_real.jsonl
