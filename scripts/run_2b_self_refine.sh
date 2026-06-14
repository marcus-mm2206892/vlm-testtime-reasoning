#!/usr/bin/env bash
# Run Qwen2-VL-2B with two-call self-refine.
set -euo pipefail
cd "$(dirname "$0")/.."

python src/run_experiment.py \
  --config configs/pilot_scienceqa.yaml \
  --model_config configs/qwen2vl_2b.yaml \
  --method self_refine \
  --output outputs/raw_generations/2b_self_refine_real.jsonl
