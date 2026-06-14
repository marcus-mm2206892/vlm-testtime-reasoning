"""Plot accuracy vs cost Pareto curves from a summary CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pareto import add_pareto_columns
from summarize_results import EXCLUDED_METHODS
from utils import ensure_parent_dir, project_root


# Each entry: (output filename, x-axis column, pareto boolean column, x-axis label)
PLOT_SPECS = [
    (
        "pareto_accuracy_vs_avg_latency.png",
        "avg_latency_seconds",
        "pareto_latency",
        "Avg latency per question (seconds)",
    ),
    (
        "pareto_accuracy_vs_avg_output_tokens.png",
        "avg_output_tokens",
        "pareto_output_tokens",
        "Avg output tokens per question",
    ),
    (
        "pareto_accuracy_vs_calls_per_question.png",
        "calls_per_question",
        "pareto_calls",
        "Model calls per question",
    ),
    (
        "pareto_accuracy_vs_latency_per_correct.png",
        "latency_per_correct",
        "pareto_latency_per_correct",
        "Latency per correct answer (seconds)",
    ),
    (
        "pareto_accuracy_vs_param_call_units.png",
        "param_call_units",
        "pareto_param_call_units",
        "Param-call units (calls × model size in B)",
    ),
]


def _point_label(row: pd.Series) -> str:
    """Short label for each experimental setup."""
    return f"{row['model']}\n{row['method']}"


def plot_pareto_curves(
    summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Create one PNG per cost metric, highlighting Pareto-efficient points."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename, cost_col, pareto_col, x_label in PLOT_SPECS:
        if cost_col not in summary.columns:
            continue

        plot_df = summary.dropna(subset=[cost_col, "accuracy"]).copy()
        if plot_df.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 6))

        for _, row in plot_df.iterrows():
            is_frontier = bool(row.get(pareto_col, False))
            marker = "*" if is_frontier else "o"
            size = 180 if is_frontier else 90
            ax.scatter(
                row[cost_col],
                row["accuracy"],
                marker=marker,
                s=size,
                zorder=3 if is_frontier else 2,
            )
            ax.annotate(
                _point_label(row),
                (row[cost_col], row["accuracy"]),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8,
                ha="left",
            )

        ax.set_xlabel(x_label)
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy vs cost (★ = Pareto-efficient)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)


def build_pareto_summary(summary_path: Path, pareto_csv_path: Path) -> pd.DataFrame:
    """Load summary CSV, add Pareto columns, and save enriched CSV."""
    summary = pd.read_csv(summary_path)
    if "method" in summary.columns:
        summary = summary[~summary["method"].isin(EXCLUDED_METHODS)].reset_index(drop=True)
    pareto_df = add_pareto_columns(summary)
    ensure_parent_dir(pareto_csv_path)
    pareto_df.to_csv(pareto_csv_path, index=False)
    return pareto_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Pareto curves (accuracy vs cost) from a summary CSV."
    )
    parser.add_argument(
        "--summary",
        default=str(project_root() / "outputs" / "summaries" / "scienceqa_pilot_summary.csv"),
        help="Input summary CSV from summarize_results.py",
    )
    parser.add_argument(
        "--output_dir",
        default=str(project_root() / "outputs" / "plots"),
        help="Directory for PNG plots",
    )
    parser.add_argument(
        "--pareto_csv",
        default=str(project_root() / "outputs" / "summaries" / "scienceqa_pilot_pareto.csv"),
        help="Output CSV with Pareto frontier columns",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary)
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary not found: {summary_path}")

    pareto_df = build_pareto_summary(summary_path, Path(args.pareto_csv))
    plot_pareto_curves(pareto_df, Path(args.output_dir))

    print(f"Pareto CSV ({len(pareto_df)} rows) -> {args.pareto_csv}")
    print(f"Plots saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
