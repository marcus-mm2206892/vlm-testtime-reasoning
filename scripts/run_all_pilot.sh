#!/usr/bin/env bash
# Run text-method pilot experiments and produce the summary table.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 2B normal ==="
bash scripts/run_2b_normal.sh

echo "=== 7B normal ==="
bash scripts/run_7b_normal.sh

echo "=== 2B reasoning ==="
bash scripts/run_2b_reasoning.sh

echo "=== 2B self_consistency (N=3) ==="
bash scripts/run_2b_self_consistency.sh

echo "=== 2B self_refine ==="
bash scripts/run_2b_self_refine.sh

echo "=== Summarizing results ==="
python src/summarize_results.py \
  --input_dir outputs/raw_generations \
  --output outputs/summaries/scienceqa_pilot_summary.csv

echo "=== Pareto plots ==="
python src/plot_pareto.py \
  --summary outputs/summaries/scienceqa_pilot_summary.csv \
  --output_dir outputs/plots \
  --pareto_csv outputs/summaries/scienceqa_pilot_pareto.csv

echo "Done. See outputs/summaries/scienceqa_pilot_summary.csv"
