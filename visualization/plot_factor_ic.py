from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


def plot_ic_series(
    ic_series: np.ndarray,
    factor_indices: Optional[Sequence[int]] = None,
    title: str = "IC Series",
):
    """
    ic_series: [T, K]
    """
    ic_series = np.asarray(ic_series)
    if ic_series.ndim != 2:
        raise ValueError(f"ic_series must be 2D [T, K], got {ic_series.shape}")

    T, K = ic_series.shape
    if factor_indices is None:
        factor_indices = list(range(min(5, K)))

    plt.figure(figsize=(10, 5))
    for k in factor_indices:
        plt.plot(ic_series[:, k], label=f"factor_{k}")
    plt.axhline(0.0, linestyle="--")
    plt.title(title)
    plt.xlabel("time")
    plt.ylabel("IC")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_ic_comparison(
    mean_ic: np.ndarray,
    title: str = "Mean IC by Factor",
):
    """
    mean_ic: [K]
    """
    mean_ic = np.asarray(mean_ic).reshape(-1)

    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(len(mean_ic)), mean_ic)
    plt.axhline(0.0, linestyle="--")
    plt.title(title)
    plt.xlabel("factor")
    plt.ylabel("mean IC")
    plt.tight_layout()
    plt.show()