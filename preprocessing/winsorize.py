import numpy as np


def winsorize_2d(
    x: np.ndarray,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> np.ndarray:
    """
    对二维数组按列做 winsorize。
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got shape={x.shape}")

    lower = np.nanquantile(x, lower_q, axis=0, keepdims=True)
    upper = np.nanquantile(x, upper_q, axis=0, keepdims=True)
    return np.clip(x, lower, upper)


def cross_sectional_winsorize_panel(
    panel_x: np.ndarray,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> np.ndarray:
    """
    对面板数据做截面 winsorize。
    输入:
        panel_x: [T, N, K]
    输出:
        [T, N, K]
    说明:
        对每个 t、每个 k，在资产维 N 上做分位数截尾。
    """
    if panel_x.ndim != 3:
        raise ValueError(f"panel_x must be 3D [T, N, K], got shape={panel_x.shape}")

    lower = np.nanquantile(panel_x, lower_q, axis=1, keepdims=True)  # [T,1,K]
    upper = np.nanquantile(panel_x, upper_q, axis=1, keepdims=True)  # [T,1,K]
    return np.clip(panel_x, lower, upper)