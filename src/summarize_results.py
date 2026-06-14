"""Aggregate scored results into a pilot summary table."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from score import load_jsonl, select_final_rows
from utils import ensure_parent_dir, load_yaml, project_root

# Methods excluded from summaries and Pareto plots (raw JSONL kept on disk).
EXCLUDED_METHODS = {"budget_forcing_wait", "budget_verify"}


def discover_jsonl_paths(input_dir: Path) -> list[Path]:
    """Find JSONL logs to summarize, excluding smoke-test files."""
    paths = sorted(input_dir.glob("*.jsonl"))
    paths = [p for p in paths if "smoke" not in p.name.lower()]
    paths = [
        p
        for p in paths
        if not any(excluded in p.name for excluded in EXCLUDED_METHODS)
    ]
    # Process *_real.jsonl last so deduplication prefers real over smoke/partial runs.
    return sorted(paths, key=lambda p: (0 if p.name.endswith("_real.jsonl") else 1, p.name))


def _load_and_deduplicate(jsonl_paths: list[Path]) -> pd.DataFrame:
    """Load JSONL files and drop duplicate log lines, preferring *_real.jsonl sources."""
    frames = []
    for path in jsonl_paths:
        df = load_jsonl(path)
        if df.empty:
            continue
        df["_source"] = path.name
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined["_source_priority"] = combined["_source"].str.endswith("_real.jsonl").astype(int)
    combined = combined.sort_values("_source_priority")
    combined = combined.drop_duplicates(
        subset=["question_id", "model", "method", "run_id"],
        keep="last",
    )
    combined = combined.drop(columns=["_source", "_source_priority"])
    if "method" in combined.columns:
        combined = combined[~combined["method"].isin(EXCLUDED_METHODS)]
    return combined


def _model_call_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only rows that correspond to actual model forward passes.

    Self-consistency logs an extra majority-vote summary row (run_id == N);
    tta_image_aug_vote logs an aggregate row (is_aggregate_row == True).
    Those rows must not count toward total_model_calls.
    """
    if df.empty:
        return df

    is_vote_summary = (df["method"] == "self_consistency") & (
        df["run_id"] >= df["calls_per_question"]
    )

    is_tta_aggregate = pd.Series([False] * len(df), index=df.index)
    if "is_aggregate_row" in df.columns:
        is_tta_aggregate = (df["method"] == "tta_image_aug_vote") & (
            df["is_aggregate_row"] == True  # noqa: E712
        )

    return df.loc[~is_vote_summary & ~is_tta_aggregate]


def aggregate_jsonl_files(jsonl_paths: list[Path]) -> pd.DataFrame:
    """
    Load multiple raw JSONL files and compute per-(benchmark, model, method) stats.
    """
    combined = _load_and_deduplicate(jsonl_paths)
    if combined.empty:
        return pd.DataFrame()

    final = select_final_rows(combined)
    model_calls = _model_call_rows(combined)

    grouped = (
        final.groupby(["benchmark", "model", "method"], as_index=False)
        .agg(
            num_questions=("question_id", "count"),
            correct_count=("correct", "sum"),
            accuracy=("correct", "mean"),
        )
    )
    grouped["correct_count"] = grouped["correct_count"].astype(int)

    call_stats = (
        model_calls.groupby(["benchmark", "model", "method"], as_index=False)
        .agg(
            total_latency_seconds=("latency_seconds", "sum"),
            total_output_tokens=("output_tokens", "sum"),
        )
    )
    call_counts = (
        final.groupby(["benchmark", "model", "method"], as_index=False)
        .agg(total_model_calls=("calls_per_question", "sum"))
    )
    call_stats = call_stats.merge(
        call_counts, on=["benchmark", "model", "method"], how="left"
    )
    grouped = grouped.merge(call_stats, on=["benchmark", "model", "method"])

    grouped["avg_calls_per_question"] = (
        grouped["total_model_calls"] / grouped["num_questions"]
    )
    # Backward-compatible alias: average model calls per question.
    grouped["calls_per_question"] = grouped["avg_calls_per_question"]

    grouped["avg_latency_per_question"] = (
        grouped["total_latency_seconds"] / grouped["num_questions"]
    )
    grouped["avg_output_tokens_per_question"] = (
        grouped["total_output_tokens"] / grouped["num_questions"]
    )
    # Backward-compatible name: average wall time per question (all calls included).
    grouped["avg_latency_seconds"] = grouped["avg_latency_per_question"]
    grouped["avg_output_tokens"] = grouped["avg_output_tokens_per_question"]

    # Cost multiplier relative to 2B normal (1 call per question baseline)
    baseline_calls = grouped.loc[
        (grouped["model"].str.contains("2b", case=False))
        & (grouped["method"] == "normal"),
        "calls_per_question",
    ]
    if not baseline_calls.empty:
        base = float(baseline_calls.iloc[0])
        grouped["cost_multiplier"] = grouped["calls_per_question"] / base
    else:
        grouped["cost_multiplier"] = grouped["calls_per_question"]

    grouped = add_efficiency_metrics(grouped)
    grouped = round_summary_columns(grouped)

    return grouped


def add_efficiency_metrics(summary: pd.DataFrame) -> pd.DataFrame:
    """Add per-correct and per-question efficiency columns."""
    summary = summary.copy()

    def _per_correct(total_col: str, out_col: str) -> None:
        summary[out_col] = summary.apply(
            lambda row: (
                row[total_col] / row["correct_count"]
                if row["correct_count"] > 0
                else float("nan")
            ),
            axis=1,
        )

    _per_correct("total_latency_seconds", "latency_per_correct")
    _per_correct("total_output_tokens", "output_tokens_per_correct")
    _per_correct("total_model_calls", "calls_per_correct")

    return summary


def add_cost_metrics(
    summary: pd.DataFrame,
    cost_config: dict[str, Any],
) -> pd.DataFrame:
    """
    Add optional dollar-cost and param-call-unit proxy columns.

    estimated_output_token_cost_usd uses output tokens only (input tokens are
    not logged yet). param_call_units = total_model_calls * model_params_b is a
    rough compute proxy — not exact FLOPs, just calls weighted by model size.
    """
    summary = summary.copy()
    estimated_costs = []
    cost_per_correct = []
    param_units = []
    param_units_per_correct = []

    for _, row in summary.iterrows():
        model_key = str(row["model"])
        cfg = cost_config.get(model_key, {})
        output_rate = float(cfg.get("output_cost_per_1m_tokens", 0.0))
        params_b = float(cfg.get("model_params_b", 0.0))

        token_cost = row["total_output_tokens"] / 1_000_000 * output_rate
        estimated_costs.append(token_cost)

        if row["correct_count"] > 0:
            cost_per_correct.append(token_cost / row["correct_count"])
        else:
            cost_per_correct.append(float("nan"))

        units = row["total_model_calls"] * params_b
        param_units.append(units)
        if row["correct_count"] > 0:
            param_units_per_correct.append(units / row["correct_count"])
        else:
            param_units_per_correct.append(float("nan"))

    summary["estimated_output_token_cost_usd"] = estimated_costs
    summary["estimated_cost_per_correct_usd"] = cost_per_correct
    summary["param_call_units"] = param_units
    summary["param_call_units_per_correct"] = param_units_per_correct

    return summary


def round_summary_columns(summary: pd.DataFrame) -> pd.DataFrame:
    """Round numeric columns for readable CSV output."""
    summary = summary.copy()
    summary["accuracy"] = summary["accuracy"].round(4)
    for col in [
        "avg_latency_seconds",
        "total_latency_seconds",
        "avg_latency_per_question",
        "latency_per_correct",
        "avg_output_tokens",
        "total_output_tokens",
        "avg_output_tokens_per_question",
        "output_tokens_per_correct",
        "avg_calls_per_question",
        "calls_per_correct",
        "cost_multiplier",
        "estimated_output_token_cost_usd",
        "estimated_cost_per_correct_usd",
        "param_call_units",
        "param_call_units_per_correct",
    ]:
        if col in summary.columns:
            summary[col] = summary[col].round(4)
    return summary


def add_gap_metrics(summary: pd.DataFrame) -> pd.DataFrame:
    """
    Add improvement_over_2b_normal, gap_to_7b_normal, and gap_closure_percent.

    gap = accuracy_7b_normal - accuracy_2b_normal
    improvement = accuracy_method - accuracy_2b_normal
    gap_closure_percent = improvement / gap * 100
    """
    summary = summary.copy()

    def _acc(model_substr: str, method: str) -> float | None:
        mask = (
            summary["model"].str.contains(model_substr, case=False)
            & (summary["method"] == method)
        )
        rows = summary.loc[mask, "accuracy"]
        return float(rows.iloc[0]) if len(rows) else None

    acc_2b_normal = _acc("2b", "normal")
    acc_7b_normal = _acc("7b", "normal")

    gap = None
    if acc_2b_normal is not None and acc_7b_normal is not None:
        gap = acc_7b_normal - acc_2b_normal

    improvements = []
    gaps_to_7b = []
    closures = []

    for _, row in summary.iterrows():
        acc = row["accuracy"]
        if acc_2b_normal is not None:
            imp = acc - acc_2b_normal
            improvements.append(round(imp, 4))
        else:
            improvements.append(None)

        if acc_7b_normal is not None:
            gaps_to_7b.append(round(acc_7b_normal - acc, 4))
        else:
            gaps_to_7b.append(None)

        if gap is not None and gap != 0 and acc_2b_normal is not None:
            imp = acc - acc_2b_normal
            closures.append(round(imp / gap * 100, 2))
        else:
            closures.append(None)

    summary["improvement_over_2b_normal"] = improvements
    summary["gap_to_7b_normal"] = gaps_to_7b
    summary["gap_closure_percent"] = closures

    return summary


def summarize(
    input_dir: Path,
    output_path: Path,
    *,
    cost_config_path: Path | None = None,
) -> pd.DataFrame:
    """Aggregate JSONL files in input_dir into one summary CSV."""
    jsonl_paths = discover_jsonl_paths(input_dir)
    if not jsonl_paths:
        raise FileNotFoundError(f"No JSONL files found in {input_dir}")

    summary = aggregate_jsonl_files(jsonl_paths)

    if cost_config_path is None:
        cost_config_path = project_root() / "configs" / "cost_config.yaml"
    if cost_config_path.exists():
        cost_config = load_yaml(cost_config_path)
        summary = add_cost_metrics(summary, cost_config)
    else:
        summary["estimated_output_token_cost_usd"] = float("nan")
        summary["estimated_cost_per_correct_usd"] = float("nan")
        summary["param_call_units"] = float("nan")
        summary["param_call_units_per_correct"] = float("nan")

    summary = add_gap_metrics(summary)

    # Sort for readable meeting table: model then method
    method_order = {
        "normal": 0,
        "reasoning": 1,
        "self_consistency": 2,
        "self_refine": 3,
        "verify_prompt": 4,
        "budget_forcing_wait": 5,
        "tta_image_aug_vote": 6,
        "question_guided_zoom": 7,
        "visual_evidence_verify": 8,
    }
    summary["_method_order"] = summary["method"].map(method_order).fillna(99)
    summary = summary.sort_values(["model", "_method_order"]).drop(columns=["_method_order"])

    ensure_parent_dir(output_path)
    summary.to_csv(output_path, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment JSONL logs.")
    parser.add_argument(
        "--input_dir",
        default=str(project_root() / "outputs" / "raw_generations"),
        help="Directory containing raw JSONL files",
    )
    parser.add_argument(
        "--output",
        default=str(project_root() / "outputs" / "summaries" / "pilot_summary.csv"),
        help="Output summary CSV path",
    )
    parser.add_argument(
        "--cost_config",
        default=str(project_root() / "configs" / "cost_config.yaml"),
        help="YAML file with per-model token cost and parameter count",
    )
    args = parser.parse_args()

    cost_path = Path(args.cost_config)
    summary = summarize(
        Path(args.input_dir),
        Path(args.output),
        cost_config_path=cost_path if cost_path.exists() else None,
    )
    print(f"Summary ({len(summary)} rows) -> {args.output}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
