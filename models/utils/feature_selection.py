from typing import Tuple

import numpy as np


def variance_filter(
    x: np.ndarray,
    threshold: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    去掉低方差因子
    """
    var = np.var(x, axis=0)
    mask = var > threshold
    return x[:, mask], mask


def correlation_filter(
    x: np.ndarray,
    threshold: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    去掉高度共线因子（简单贪心）
    """
    corr = np.corrcoef(x, rowvar=False)
    K = corr.shape[0]

    keep = np.ones(K, dtype=bool)

    for i in range(K):
        if not keep[i]:
            continue
        for j in range(i + 1, K):
            if keep[j] and abs(corr[i, j]) > threshold:
                keep[j] = False

    return x[:, keep], keep


def topk_by_ic(
    ic: np.ndarray,
    k: int,
    use_abs: bool = True,
) -> np.ndarray:
    """
    选择 IC 最大的 k 个因子
    """
    score = np.abs(ic) if use_abs else ic
    idx = np.argsort(score)[-k:]
    return idx