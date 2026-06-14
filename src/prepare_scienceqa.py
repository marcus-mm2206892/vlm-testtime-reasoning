"""
Download a small ScienceQA-IMG sample and convert it to our CSV + image format.

Usage (from repo root):
    python src/prepare_scienceqa.py

This script downloads lmms-lab/ScienceQA-IMG from Hugging Face, samples up to
500 validation examples (or the first available split), saves images locally,
and writes data/sample/scienceqa_sample.csv for the evaluation harness.

TODO: Add MathVista, MMMU, and MMBench preparation scripts following this pattern.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

# Allow running as `python src/prepare_scienceqa.py` from repo root.
_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from utils import ensure_parent_dir, project_root

# Letters used for multiple-choice options (ScienceQA has up to 5 choices;
# we support A–E but the pilot harness expects A–D for most benchmarks).
CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

DATASET_NAME = "lmms-lab/ScienceQA-IMG"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a small ScienceQA-IMG sample for local evaluation."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Maximum number of examples to export (default: 500)",
    )
    parser.add_argument(
        "--output-csv",
        default="data/sample/scienceqa_sample.csv",
        help="Output CSV path relative to repo root",
    )
    parser.add_argument(
        "--image-dir",
        default="data/sample/images",
        help="Directory for saved images relative to repo root",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Dataset split to use (default: validation if available)",
    )
    return parser.parse_args()


def pick_split(dataset_dict, preferred: str | None = None) -> str:
    """Choose validation split when available, else the first split."""
    available = list(dataset_dict.keys())
    if not available:
        raise ValueError("Dataset has no splits.")

    if preferred and preferred in available:
        return preferred
    if "validation" in available:
        return "validation"
    return available[0]


def index_to_letter(index: int) -> str:
    """Convert a 0-based choice index to A, B, C, D, ..."""
    if index < 0 or index >= len(CHOICE_LETTERS):
        raise ValueError(f"Answer index {index} is out of range for A–Z mapping.")
    return CHOICE_LETTERS[index]


def format_choices(choices: list | tuple | str) -> str:
    """
    Convert choices to: A. opt one | B. opt two | C. opt three | ...

    Accepts a list/tuple of strings or an already-formatted pipe-separated string.
    """
    if isinstance(choices, str):
        # Already formatted or a single string — return as-is if it looks formatted.
        if "|" in choices and any(f"{L}." in choices for L in "ABCD"):
            return choices.strip()
        return f"A. {choices.strip()}"

    if not choices:
        raise ValueError("Empty choices list.")

    parts = []
    for i, choice in enumerate(choices):
        letter = CHOICE_LETTERS[i]
        text = str(choice).strip()
        parts.append(f"{letter}. {text}")
    return " | ".join(parts)


def answer_to_letter(answer) -> str:
    """
    Convert a dataset answer to a single letter (A/B/C/D/...).

    Handles integer indices (0 -> A), numeric strings, and existing letters.
    """
    if answer is None:
        raise ValueError("Missing answer.")

    # Integer or float index (e.g. 0, 1, 2, 3)
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        return index_to_letter(int(answer))

    text = str(answer).strip()

    # Numeric string index
    if text.isdigit():
        return index_to_letter(int(text))

    # Already a letter like "A" or "(B)"
    upper = text.upper().strip("(). ")
    if len(upper) == 1 and upper in CHOICE_LETTERS:
        return upper

    raise ValueError(f"Cannot convert answer {answer!r} to A/B/C/D.")


def save_image(image_obj, dest: Path) -> None:
    """Save a Hugging Face / PIL image object to disk as PNG."""
    ensure_parent_dir(dest)

    if isinstance(image_obj, Image.Image):
        img = image_obj.convert("RGB")
    elif hasattr(image_obj, "convert"):
        img = image_obj.convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image_obj)}")

    img.save(dest, format="PNG")


def inspect_dataset(dataset_dict) -> None:
    """Print available splits and column names for schema inspection."""
    print("\n=== Dataset inspection ===")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Available splits: {list(dataset_dict.keys())}")

    for split_name, split_data in dataset_dict.items():
        print(f"\nSplit '{split_name}':")
        print(f"  num_rows: {len(split_data)}")
        print(f"  column names: {split_data.column_names}")

        if len(split_data) > 0:
            example = split_data[0]
            print("  first row preview:")
            for key, value in example.items():
                if key == "image":
                    print(f"    {key}: <{type(value).__name__}>")
                elif key == "choices" and isinstance(value, list):
                    print(f"    {key}: {value}")
                else:
                    preview = str(value)
                    if len(preview) > 120:
                        preview = preview[:117] + "..."
                    print(f"    {key}: {preview}")


def build_rows(
    split_data,
    split_name: str,
    limit: int,
    image_dir: Path,
    image_rel_prefix: str = "images",
) -> list[dict]:
    """
    Convert dataset rows into records for our CSV format.

    Skips rows with missing images or invalid answers, with a printed warning.
    """
    rows = []
    skipped = 0

    for idx, example in enumerate(split_data):
        if len(rows) >= limit:
            break

        question_id = f"scienceqa_{split_name}_{idx:04d}"

        # --- Image ---
        image_obj = example.get("image")
        if image_obj is None:
            print(f"  [skip] {question_id}: no image")
            skipped += 1
            continue

        image_filename = f"{question_id}.png"
        image_path_abs = image_dir / image_filename
        try:
            save_image(image_obj, image_path_abs)
        except (OSError, TypeError, ValueError) as exc:
            print(f"  [skip] {question_id}: could not save image ({exc})")
            skipped += 1
            continue

        # --- Question ---
        question = str(example.get("question", "")).strip()
        if not question:
            print(f"  [skip] {question_id}: empty question")
            skipped += 1
            continue

        # --- Choices ---
        raw_choices = example.get("choices")
        try:
            choices_str = format_choices(raw_choices)
        except ValueError as exc:
            print(f"  [skip] {question_id}: {exc}")
            skipped += 1
            continue

        # --- Gold answer ---
        raw_answer = example.get("answer")
        try:
            gold_answer = answer_to_letter(raw_answer)
        except ValueError as exc:
            print(f"  [skip] {question_id}: {exc}")
            skipped += 1
            continue

        rows.append(
            {
                "id": question_id,
                "image_path": f"{image_rel_prefix}/{image_filename}",
                "question": question,
                "choices": choices_str,
                "gold_answer": gold_answer,
            }
        )

    print(f"\nCollected {len(rows)} examples ({skipped} skipped).")
    return rows


def main() -> None:
    args = parse_args()
    root = project_root()

    output_csv = root / args.output_csv
    image_dir = root / args.image_dir
    image_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATASET_NAME} from Hugging Face (this may take a while)...")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing package 'datasets'. Install with: pip install datasets"
        ) from exc

    dataset_dict = load_dataset(DATASET_NAME)
    inspect_dataset(dataset_dict)

    split_name = pick_split(dataset_dict, preferred=args.split)
    split_data = dataset_dict[split_name]
    print(f"\nUsing split: {split_name} (limit={args.limit})")

    rows = build_rows(
        split_data=split_data,
        split_name=split_name,
        limit=args.limit,
        image_dir=image_dir,
    )

    if not rows:
        raise SystemExit("No valid examples were exported. Check warnings above.")

    df = pd.DataFrame(rows, columns=["id", "image_path", "question", "choices", "gold_answer"])
    ensure_parent_dir(output_csv)
    df.to_csv(output_csv, index=False)

    print(f"\nSaved {len(df)} rows -> {output_csv}")
    print(f"Saved images -> {image_dir}")
    print("\nTo run the harness on this sample, point your config at:")
    print(f"  data_path: {args.output_csv}")
    print(f"  image_root: data/sample")


if __name__ == "__main__":
    main()
