"""Main entry point: run a VLM evaluation experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

# Allow running as `python src/run_experiment.py` from repo root
_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from load_data import load_questions_csv
from load_model import load_model
from methods import (
    parse_budget_forcing_config,
    parse_question_guided_zoom_config,
    parse_tta_image_aug_vote_config,
    parse_visual_evidence_verify_config,
    run_method,
)
from utils import ensure_parent_dir, load_yaml, project_root, resolve_image_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VLM test-time reasoning evaluation (inference only)."
    )
    parser.add_argument("--config", required=True, help="Experiment config YAML")
    parser.add_argument("--model_config", required=True, help="Model config YAML")
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "normal",
            "reasoning",
            "self_consistency",
            "self_refine",
            "verify_prompt",
            "budget_forcing_wait",
            "tta_image_aug_vote",
            "question_guided_zoom",
            "visual_evidence_verify",
        ],
        help="Test-time reasoning method",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output JSONL file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of questions (for quick tests)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = project_root()

    exp_cfg = load_yaml(root / args.config)
    model_cfg = load_yaml(root / args.model_config)

    data_path = root / exp_cfg["data_path"]
    image_root = root / exp_cfg["image_root"]
    prompts_dir = root / exp_cfg.get("prompts_dir", "prompts")
    benchmark = exp_cfg.get("benchmark", "unknown")
    self_consistency_n = int(exp_cfg.get("self_consistency_n", 3))
    budget_forcing = parse_budget_forcing_config(exp_cfg.get("budget_forcing"))
    tta_image_aug_vote = parse_tta_image_aug_vote_config(exp_cfg.get("tta_image_aug_vote"))
    question_guided_zoom = parse_question_guided_zoom_config(exp_cfg.get("question_guided_zoom"))
    visual_evidence_verify = parse_visual_evidence_verify_config(
        exp_cfg.get("visual_evidence_verify")
    )

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = root / output_path
    ensure_parent_dir(output_path)

    # Fresh run: truncate output file
    output_path.write_text("", encoding="utf-8")

    df = load_questions_csv(data_path)
    if args.limit:
        df = df.head(args.limit)

    print(f"Benchmark: {benchmark}")
    print(f"Model: {model_cfg.get('model_id')}")
    print(f"Method: {args.method}")
    print(f"Questions: {len(df)}")
    print(f"Output: {output_path}")

    bundle = load_model(model_cfg)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        image_path = resolve_image_path(image_root, row.image_path)

        if not image_path.exists():
            print(f"Warning: image missing for {row.id}: {image_path}")

        run_method(
            method=args.method,
            row=row,
            bundle=bundle,
            prompts_dir=prompts_dir,
            image_path=image_path,
            benchmark=benchmark,
            output_jsonl=output_path,
            self_consistency_n=self_consistency_n,
            budget_forcing=budget_forcing,
            tta_image_aug_vote=tta_image_aug_vote,
            question_guided_zoom=question_guided_zoom,
            visual_evidence_verify=visual_evidence_verify,
        )

    print(f"Done. Logs written to {output_path}")


if __name__ == "__main__":
    main()
