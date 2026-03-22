from typing import Optional

import numpy as np


def zscore_2d(
    x: np.ndarray,
    axis: int = 0,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    对二维数组做 z-score 标准化。
    """
    mean = np.nanmean(x, axis=axis, keepdims=True)
    std = np.nanstd(x, axis=axis, keepdims=True)
    return (x - mean) / (std + eps)


def cross_sectional_zscore(
    panel_x: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    对面板数据做截面标准化。
    输入:
        panel_x: [T, N, K]
    输出:
        [T, N, K]
    说明:
        对每个 t、每个 k，在资产维 N 上标准化。
    """
    if panel_x.ndim != 3:
        raise ValueError(f"panel_x must be 3D [T, N, K], got shape={panel_x.shape}")

    mean = np.nanmean(panel_x, axis=1, keepdims=True)   # [T, 1, K]
    std = np.nanstd(panel_x, axis=1, keepdims=True)     # [T, 1, K]
    return (panel_x - mean) / (std + eps)


def rolling_time_zscore_panel(
    panel_x: np.ndarray,
    window: int,
    eps: float = 1e-8,
    min_periods: Optional[int] = None,
) -> np.ndarray:
    """
    对面板数据做滚动时序标准化。
    输入:
        panel_x: [T, N, K]
    输出:
        [T, N, K]
    说明:
        对每个资产 i、每个因子 k，在时间维 T 上滚动标准化。
    """
    if panel_x.ndim != 3:
        raise ValueError(f"panel_x must be 3D [T, N, K], got shape={panel_x.shape}")
    if window < 1:
        raise ValueError("window must be >= 1")

    T, N, K = panel_x.shape
    min_periods = min_periods or window
    out = np.full_like(panel_x, fill_value=np.nan, dtype=float)

    for t in range(T):
        start = max(0, t - window + 1)
        hist = panel_x[start:t + 1]  # [w, N, K]
        if hist.shape[0] < min_periods:
            continue

        mean = np.nanmean(hist, axis=0, keepdims=False)   # [N, K]
        std = np.nanstd(hist, axis=0, keepdims=False)     # [N, K]
        out[t] = (panel_x[t] - mean) / (std + eps)

    return out