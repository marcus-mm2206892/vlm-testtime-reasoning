#!/usr/bin/env bash
# Run Qwen2-VL-2B with self-consistency (N=3 reasoning samples).
set -euo pipefail
cd "$(dirname "$0")/.."

python src/run_experiment.py \
  --config configs/pilot_scienceqa.yaml \
  --model_config configs/qwen2vl_2b.yaml \
  --method self_consistency \
  --output outputs/raw_generations/2b_self_consistency_n3_real.jsonl
