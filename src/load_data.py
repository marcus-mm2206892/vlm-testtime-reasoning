"""Load evaluation datasets from CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_questions_csv(data_path: str | Path) -> pd.DataFrame:
    """
    Load a multiple-choice VQA dataset from CSV.

    Expected columns: id, image_path, question, choices, gold_answer

    TODO: Add ScienceQA loader with official split handling.
    TODO: Add MathVista, MMMU, and MMBench dataset adapters.
    """
    df = pd.read_csv(data_path)
    required = {"id", "image_path", "question", "choices", "gold_answer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    df["gold_answer"] = df["gold_answer"].astype(str).str.strip().str.upper()
    return df
