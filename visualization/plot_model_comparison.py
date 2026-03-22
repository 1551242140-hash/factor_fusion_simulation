from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_metric_bar(
    df: pd.DataFrame,
    metric_col: str,
    model_col: str = "model_name",
    title: Optional[str] = None,
):
    """
    df 至少包含 model_col 和 metric_col
    """
    if metric_col not in df.columns:
        raise ValueError(f"{metric_col} not found in DataFrame")

    plot_df = df[[model_col, metric_col]].copy()
    plot_df = plot_df.groupby(model_col)[metric_col].mean().sort_values(ascending=False)

    plt.figure(figsize=(10, 5))
    plt.bar(plot_df.index.astype(str), plot_df.values)
    plt.title(title or f"{metric_col} by model")
    plt.xlabel("model")
    plt.ylabel(metric_col)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()


def plot_metric_heatmap(
    df: pd.DataFrame,
    row_col: str = "model_name",
    col_col: str = "factor_scenario",
    value_col: str = "cs_spearman_ic_mean",
    title: Optional[str] = None,
):
    """
    简单 heatmap
    """
    pivot = df.pivot_table(
        index=row_col,
        columns=col_col,
        values=value_col,
        aggfunc="mean",
    )

    plt.figure(figsize=(10, 6))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar()
    plt.xticks(np.arange(len(pivot.columns)), pivot.columns, rotation=30)
    plt.yticks(np.arange(len(pivot.index)), pivot.index)
    plt.title(title or f"{value_col} heatmap")
    plt.tight_layout()
    plt.show()


def plot_model_rank(
    df: pd.DataFrame,
    metric_col: str = "cs_spearman_ic_mean",
    higher_is_better: bool = True,
    title: Optional[str] = None,
):
    """
    按指标均值排序画图
    """
    rank_df = df.groupby("model_name")[metric_col].mean()
    rank_df = rank_df.sort_values(ascending=not higher_is_better)

    plt.figure(figsize=(10, 5))
    plt.plot(np.arange(len(rank_df)), rank_df.values, marker="o")
    plt.xticks(np.arange(len(rank_df)), rank_df.index, rotation=30)
    plt.title(title or f"Model rank by {metric_col}")
    plt.ylabel(metric_col)
    plt.tight_layout()
    plt.show()