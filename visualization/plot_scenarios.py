from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


def plot_market_series(
    market_return: np.ndarray,
    market_vol: Optional[np.ndarray] = None,
    title: str = "Market Latent Series",
):
    market_return = np.asarray(market_return).reshape(-1)

    plt.figure(figsize=(10, 4))
    plt.plot(market_return, label="market_return")
    if market_vol is not None:
        plt.plot(np.asarray(market_vol).reshape(-1), label="market_vol")
    plt.title(title)
    plt.xlabel("time")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_regime_path(
    regimes: np.ndarray,
    title: str = "Regime Path",
):
    regimes = np.asarray(regimes).reshape(-1)

    plt.figure(figsize=(10, 3))
    plt.step(np.arange(len(regimes)), regimes, where="post")
    plt.title(title)
    plt.xlabel("time")
    plt.ylabel("regime")
    plt.tight_layout()
    plt.show()


def plot_factor_distribution(
    X: np.ndarray,
    time_idx: int = 0,
    factor_indices: Optional[Sequence[int]] = None,
    title: str = "Factor Cross-sectional Distribution",
):
    """
    X: [T, N, K]
    画某个时间点若干因子的截面分布
    """
    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError(f"X must be [T, N, K], got {X.shape}")

    T, N, K = X.shape
    if factor_indices is None:
        factor_indices = list(range(min(4, K)))

    plt.figure(figsize=(10, 5))
    for k in factor_indices:
        vals = X[time_idx, :, k]
        plt.hist(vals, bins=30, alpha=0.5, label=f"factor_{k}")
    plt.title(title)
    plt.xlabel("value")
    plt.ylabel("frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()