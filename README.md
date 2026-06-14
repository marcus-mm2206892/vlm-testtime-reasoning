# Efficient Test-Time Reasoning in Compressed Vision-Language Models

An **inference-only** harness: compare Qwen2-VL-2B vs Qwen2-VL-7B on multiple-choice VQA, and test whether extra inference-time compute on the 2B model closes the accuracy gap to 7B.

## Why inference-only

We ask: *can we recover compact-model performance with smarter inference instead of bigger weights or fine-tuning?* Training adds confounds (data, compute, hyperparameters). Keeping everything at inference time gives a clean quality vs efficiency comparison.

## What I ran (first pilot)

**Benchmark:** 500 ScienceQA-IMG validation questions (`data/sample/scienceqa_sample.csv`)

**Hardware:** macOS (Apple Silicon). Model configs use `device: mps`. On **Windows or a machine with an NVIDIA GPU**, set `device: auto` in `configs/qwen2vl_2b.yaml` and `configs/qwen2vl_7b.yaml` so the harness picks CUDA.

**Models:** Qwen2-VL-2B-Instruct (compact) and Qwen2-VL-7B-Instruct (baseline).

### Methods with full results (500 questions)

| Method | Calls / Q | Accuracy (2B) | Cost vs 2B normal | Gap closure* |
|--------|-----------|---------------|-------------------|--------------|
| `normal` | 1 | 69.6% | 1.0× | — (baseline) |
| `reasoning` | 1 | 69.8% | 1.0× | 8% |
| `self_consistency` (N=3) | 3 | 69.8% | 3.0× | 8% |
| `self_refine` | 2 | **70.6%** | 2.0× | **42%** |
| `normal` (7B) | 1 | **72.0%** | — | target |

\*Gap closure = how much of the (7B − 2B) accuracy gap this method closes. See below.

**7B baseline:** 72.0% accuracy with one call per question — a **2.4 point** gap over 2B normal.

**Best 2B method so far:** `self_refine` at 70.6% (2 calls/question), closing ~42% of the gap.

### VLM-specific methods (500 questions, separate summary)

These modify or re-use **visual evidence** at inference time (no training):

| Method | Calls / Q | Accuracy (2B) | Notes |
|--------|-----------|---------------|-------|
| `tta_image_aug_vote` | 5 | 69.0% | Multi-crop views + majority vote |
| `question_guided_zoom` | ~3 | 69.0% | Pick region → answer on full + zoom → arbitrate |
| `visual_evidence_verify` | 3 | 69.6% | Draft → visual clue → verify |

None beat 2B normal on this pilot; all cost 3–5× more calls.

### Not in the summary table yet

- **`budget_forcing_wait`** — implemented but still running (very slow on Mac). Excluded from summaries until the full 500-question run finishes.
- **`verify_prompt`** — implemented, not run on all 500 yet.

## What each method does (and where the idea comes from)

| Method | What it does | Based on |
|--------|--------------|----------|
| `normal` | One direct-answer call | Standard VLM inference |
| `reasoning` | Chain-of-thought-style prompt, one call | [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) (Wei et al., 2022) |
| `self_consistency` | N reasoning samples, majority vote | [Self-Consistency](https://arxiv.org/abs/2203.11171) (Wang et al., 2022) |
| `self_refine` | Answer, then review + finalize (2 calls) | [Self-Refine](https://arxiv.org/abs/2303.17651) (Madaan et al., 2023) |
| `verify_prompt` | Single call with “verify before you finalize” prompt | Prompt-only (verify-then-answer spirit; not multi-step CoVe) |
| `budget_forcing_wait` | Suppress early `Final answer:`, append “Wait”, continue | Adapted from [s1 test-time scaling](https://arxiv.org/abs/2501.19393) (Muennighoff et al., 2025) |
| `tta_image_aug_vote` | Run VLM on several crops/zooms, majority vote | Test-time augmentation + ensembling (classic TTA idea, applied to VLMs) |
| `question_guided_zoom` | Model picks a region, answers on full + zoomed crop | Visual search / zoom (similar spirit to [V*](https://arxiv.org/abs/2312.14135), Wu et al., 2023) |
| `visual_evidence_verify` | Draft answer → generate visual clue → verify | Multi-step verification adapted for vision (related to [Chain-of-Verification](https://arxiv.org/abs/2309.11495), Dhuliawala et al., 2023) |

Prompt templates for each method live in `prompts/` (e.g. `prompts/reasoning.txt`, `prompts/self_refine_answer.txt`).

## Gap analysis columns

The summary CSVs add three columns relative to the 2B/7B baselines:

- **`improvement_over_2b_normal`** — this method’s accuracy minus 2B `normal` accuracy (e.g. +0.01 = +1 point).
- **`gap_to_7b_normal`** — how far this method still is below 7B `normal` (e.g. 0.014 = 1.4 points below 7B).
- **`gap_closure_percent`** — `(accuracy − 2B normal) / (7B normal − 2B normal) × 100`. Example: 42% means the method recovered 42% of the gap between 2B and 7B baselines. 100% = matched 7B; 0% = same as 2B normal.

## Summary table columns

Main table: `outputs/summaries/scienceqa_pilot_summary.csv`  
VLM-specific table: `outputs/summaries/scienceqa_vlm_specific_summary.csv`

| Column | Meaning |
|--------|---------|
| `benchmark` | Dataset name (`pilot_scienceqa`) |
| `model` | `qwen2vl_2b` or `qwen2vl_7b` |
| `method` | Inference method |
| `num_questions` | Questions evaluated |
| `correct_count` | Number correct |
| `accuracy` | Fraction correct |
| `avg_latency_seconds` | Mean wall-clock time per question (all calls included) |
| `total_latency_seconds` | Sum of latency across all model calls |
| `avg_output_tokens` | Mean output tokens per question |
| `total_output_tokens` | Sum of output tokens |
| `calls_per_question` | Model forward passes per question |
| `cost_multiplier` | Calls per question relative to 2B `normal` (= 1.0) |
| `latency_per_correct` | Total latency ÷ correct count |
| `param_call_units` | Rough compute proxy: `total_model_calls × model size (B)` |
| `improvement_over_2b_normal`, `gap_to_7b_normal`, `gap_closure_percent` | Gap analysis (above) |

Optional cost columns (`estimated_output_token_cost_usd`, etc.) come from `configs/cost_config.yaml`.

## Important files

| Path | Purpose |
|------|---------|
| `outputs/summaries/scienceqa_pilot_summary.csv` | **Main results table** (text methods + baselines) |
| `outputs/summaries/scienceqa_vlm_specific_summary.csv` | **VLM-specific results** |
| `outputs/raw_generations/*.jsonl` | Per-question logs (prompt, raw output, parsed answer, latency) |
| `outputs/raw_generations/vlm_specific/*.jsonl` | VLM-specific run logs |
| `outputs/plots/` | Pareto plots (accuracy vs cost), after running `plot_pareto.py` |
| `prompts/` | Prompt templates per method |
| `configs/pilot_scienceqa.yaml` | Dataset path, method settings (e.g. self-consistency N=3) |
| `configs/qwen2vl_2b.yaml`, `configs/qwen2vl_7b.yaml` | Model name, device, token limits |
| `src/run_experiment.py` | Run one experiment |
| `src/summarize_results.py` | Build summary CSV from JSONL logs |
| `src/methods.py` | Method implementations |

## Project layout

```
configs/       Experiment + model settings
data/sample/   Pilot CSV + images
prompts/       Prompt templates
src/           Harness (load model, run methods, score, summarize)
scripts/       Shell wrappers for batch runs
outputs/       raw_generations/ (JSONL), summaries/ (CSV), plots/ (PNG)
```

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run one experiment:

```bash
python src/run_experiment.py \
  --config configs/pilot_scienceqa.yaml \
  --model_config configs/qwen2vl_2b.yaml \
  --method self_refine \
  --output outputs/raw_generations/2b_self_refine_real.jsonl
```

Summarize all logs in a directory:

```bash
python src/summarize_results.py \
  --input_dir outputs/raw_generations \
  --output outputs/summaries/scienceqa_pilot_summary.csv
```

Or run the full text-method pilot:

```bash
bash scripts/run_all_pilot.sh
```

VLM-specific methods:

```bash
bash scripts/run_vlm_specific_pilot.sh
```

## TODO — next steps

1. **Finish `budget_forcing_wait`** on all 500 questions (currently in progress).
2. **Run `verify_prompt`** on the full pilot set.
3. **Scale to full benchmarks** — add dataset loaders in `src/load_data.py`:
   - **ScienceQA** (full validation/test split, not just 500-sample pilot)
   - **MathVista** — math + visual reasoning
   - **MMMU** — multi-discipline multimodal understanding
   - **MMBench** — broad VLM benchmark
4. **Try stronger self-consistency** (N=5 instead of N=3).
5. **Re-run on GPU** — compare Mac CPU/MPS timings vs NVIDIA CUDA for fair latency numbers.
6. **Pareto analysis** — run `src/plot_pareto.py` once all methods are complete.

## License

See [LICENSE](LICENSE).
