"""Score raw JSONL generation logs into per-question CSV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from utils import ensure_parent_dir, project_root


def load_jsonl(path: Path) -> pd.DataFrame:
    """Read a JSONL file into a DataFrame."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return pd.DataFrame(records)


def select_final_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one scored row per (question_id, model, method).

    For self_consistency, prefer the majority-vote summary row (max run_id).
    For other methods, use run_id == 0 (or the only row).
    """
    if df.empty:
        return df

    rows = []
    for (_, _, method), group in df.groupby(["question_id", "model", "method"]):
        if method == "self_consistency":
            # Summary line has the highest run_id (majority-vote aggregate)
            row = group.loc[group["run_id"].idxmax()]
        elif method == "tta_image_aug_vote":
            # Prefer the aggregate voting row (not counted as a model call)
            if "is_aggregate_row" in group.columns:
                agg = group[group["is_aggregate_row"] == True]  # noqa: E712
                if not agg.empty:
                    row = agg.iloc[0]
                else:
                    row = group.loc[group["run_id"].idxmax()]
            else:
                row = group.loc[group["run_id"].idxmax()]
        elif (group["run_id"] == 0).any():
            row = group.loc[group["run_id"] == 0].iloc[0]
        else:
            row = group.iloc[0]
        rows.append(row)

    return pd.DataFrame(rows).reset_index(drop=True)


def score_jsonl(input_path: Path, output_path: Path | None = None) -> pd.DataFrame:
    """
    Read raw JSONL and write a scored CSV with one row per question.

    If output_path is None, writes alongside input in outputs/scored/.
    """
    df = load_jsonl(input_path)
    if df.empty:
        raise ValueError(f"No records found in {input_path}")

    final = select_final_rows(df)

    if output_path is None:
        scored_dir = project_root() / "outputs" / "scored"
        output_path = scored_dir / (input_path.stem + "_scored.csv")

    ensure_parent_dir(output_path)
    final.to_csv(output_path, index=False)
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description="Score raw JSONL generation logs.")
    parser.add_argument("--input", required=True, help="Path to raw JSONL file")
    parser.add_argument(
        "--output",
        default=None,
        help="Path to scored CSV (default: outputs/scored/<stem>_scored.csv)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else None
    scored = score_jsonl(input_path, output_path)
    out = output_path or (project_root() / "outputs" / "scored" / (input_path.stem + "_scored.csv"))
    print(f"Scored {len(scored)} questions -> {out}")


if __name__ == "__main__":
    main()
