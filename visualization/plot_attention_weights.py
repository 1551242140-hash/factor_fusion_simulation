from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_factor_attention_heatmap(
    factor_weights: np.ndarray,
    sample_idx: int = 0,
    title: str = "Factor Attention Heatmap",
):
    """
    factor_weights: [B, L, K]
    展示某个样本的 [L, K]
    """
    factor_weights = np.asarray(factor_weights)
    if factor_weights.ndim != 3:
        raise ValueError(f"factor_weights must be [B, L, K], got {factor_weights.shape}")

    mat = factor_weights[sample_idx]

    plt.figure(figsize=(8, 5))
    plt.imshow(mat, aspect="auto")
    plt.colorbar()
    plt.xlabel("factor")
    plt.ylabel("lookback step")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_time_attention_heatmap(
    time_weights: np.ndarray,
    sample_idx: int = 0,
    title: str = "Time Attention Heatmap",
):
    """
    time_weights: [B, L, K]
    """
    time_weights = np.asarray(time_weights)
    if time_weights.ndim != 3:
        raise ValueError(f"time_weights must be [B, L, K], got {time_weights.shape}")

    mat = time_weights[sample_idx]

    plt.figure(figsize=(8, 5))
    plt.imshow(mat, aspect="auto")
    plt.colorbar()
    plt.xlabel("factor")
    plt.ylabel("lookback step")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_mean_attention_bar(
    attention_weights: np.ndarray,
    axis_name: str = "factor",
    title: str = "Mean Attention",
):
    """
    attention_weights: [B, L, K]
    如果 axis_name='factor'，对 [B,L] 平均，得到 [K]
    如果 axis_name='time'，对 [B,K] 平均，得到 [L]
    """
    aw = np.asarray(attention_weights)
    if aw.ndim != 3:
        raise ValueError(f"attention_weights must be [B, L, K], got {aw.shape}")

    if axis_name == "factor":
        vals = aw.mean(axis=(0, 1))
        xlabel = "factor"
    elif axis_name == "time":
        vals = aw.mean(axis=(0, 2))
        xlabel = "time"
    else:
        raise ValueError("axis_name must be 'factor' or 'time'")

    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(len(vals)), vals)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("mean attention")
    plt.tight_layout()
    plt.show()