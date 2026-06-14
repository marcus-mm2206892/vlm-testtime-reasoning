#!/usr/bin/env bash
# Run VLM-specific test-time methods on the ScienceQA pilot sample.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR="outputs/raw_generations/vlm_specific"
mkdir -p "$OUT_DIR"

run_one() {
  local model_cfg="$1"
  local method="$2"
  local out_file="$3"
  python src/run_experiment.py \
    --config configs/pilot_scienceqa.yaml \
    --model_config "$model_cfg" \
    --method "$method" \
    --output "$out_file"
}

echo "=== Qwen2-VL-2B normal ==="
run_one configs/qwen2vl_2b.yaml normal "$OUT_DIR/2b_normal_real.jsonl"

echo "=== Qwen2-VL-7B normal ==="
run_one configs/qwen2vl_7b.yaml normal "$OUT_DIR/7b_normal_real.jsonl"

echo "=== Qwen2-VL-2B tta_image_aug_vote ==="
run_one configs/qwen2vl_2b.yaml tta_image_aug_vote "$OUT_DIR/2b_tta_image_aug_vote_real.jsonl"

echo "=== Qwen2-VL-2B question_guided_zoom ==="
run_one configs/qwen2vl_2b.yaml question_guided_zoom "$OUT_DIR/2b_question_guided_zoom_real.jsonl"

echo "=== Qwen2-VL-2B visual_evidence_verify ==="
run_one configs/qwen2vl_2b.yaml visual_evidence_verify "$OUT_DIR/2b_visual_evidence_verify_real.jsonl"

echo "=== Summarizing VLM-specific results ==="
python src/summarize_results.py \
  --input_dir "$OUT_DIR" \
  --output outputs/summaries/scienceqa_vlm_specific_summary.csv

echo "Done. Raw logs: $OUT_DIR/"
echo "      Summary: outputs/summaries/scienceqa_vlm_specific_summary.csv"
