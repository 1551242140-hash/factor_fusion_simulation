from typing import Optional

import numpy as np
import pandas as pd


def compute_cross_sectional_ic(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "spearman",
) -> np.ndarray:
    """
    单期截面 IC
    x: [N, K]
    y: [N]
    """
    x_df = pd.DataFrame(x)
    y_ser = pd.Series(y)

    ic = x_df.corrwith(y_ser, method=method)
    return ic.values


def compute_ic_series(
    x: np.ndarray,
    y: np.ndarray,
    time_index: np.ndarray,
    method: str = "spearman",
) -> np.ndarray:
    """
    计算时间序列 IC
    输出: [T, K]
    """
    df = pd.DataFrame(x)
    df["y"] = y
    df["t"] = time_index

    ic_list = []
    for t, g in df.groupby("t"):
        xi = g.drop(columns=["y", "t"]).values
        yi = g["y"].values
        ic = compute_cross_sectional_ic(xi, yi, method=method)
        ic_list.append(ic)

    return np.vstack(ic_list)


def compute_rolling_ic(
    ic_series: np.ndarray,
    window: int,
    min_periods: Optional[int] = None,
) -> np.ndarray:
    """
    滚动 IC 均值
    """
    T, K = ic_series.shape
    min_periods = min_periods or window

    out = np.full_like(ic_series, fill_value=np.nan)

    for t in range(T):
        start = max(0, t - window + 1)
        hist = ic_series[start:t + 1]

        if hist.shape[0] < min_periods:
            continue

        out[t] = np.nanmean(hist, axis=0)

    return out