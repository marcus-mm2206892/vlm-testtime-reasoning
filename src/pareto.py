"""Pareto frontier helpers for accuracy vs cost trade-off analysis."""

from __future__ import annotations

import pandas as pd


def is_pareto_efficient(
    df: pd.DataFrame,
    cost_col: str,
    accuracy_col: str = "accuracy",
) -> pd.Series:
    """
    Return a boolean mask: True for Pareto-efficient rows.

    We maximize accuracy and minimize cost. A point is dominated if another
    point has accuracy >= its accuracy AND cost <= its cost, with at least
    one of those comparisons strict.

    Rows with missing cost or accuracy are marked False (not on the frontier).
    """
    if df.empty:
        return pd.Series(dtype=bool)

    costs = pd.to_numeric(df[cost_col], errors="coerce")
    accuracies = pd.to_numeric(df[accuracy_col], errors="coerce")
    n = len(df)
    efficient = []

    for i in range(n):
        cost_i = costs.iloc[i]
        acc_i = accuracies.iloc[i]
        if pd.isna(cost_i) or pd.isna(acc_i):
            efficient.append(False)
            continue

        dominated = False
        for j in range(n):
            if i == j:
                continue
            cost_j = costs.iloc[j]
            acc_j = accuracies.iloc[j]
            if pd.isna(cost_j) or pd.isna(acc_j):
                continue
            if acc_j >= acc_i and cost_j <= cost_i:
                if acc_j > acc_i or cost_j < cost_i:
                    dominated = True
                    break
        efficient.append(not dominated)

    return pd.Series(efficient, index=df.index)


def add_pareto_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add pareto_* boolean columns for each supported cost metric."""
    out = df.copy()
    cost_columns = {
        "pareto_latency": "avg_latency_seconds",
        "pareto_output_tokens": "avg_output_tokens",
        "pareto_calls": "calls_per_question",
        "pareto_latency_per_correct": "latency_per_correct",
        "pareto_param_call_units": "param_call_units",
    }
    for pareto_col, cost_col in cost_columns.items():
        if cost_col in out.columns:
            out[pareto_col] = is_pareto_efficient(out, cost_col)
        else:
            out[pareto_col] = False
    return out
