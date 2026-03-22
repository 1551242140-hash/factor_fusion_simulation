from typing import Dict, Tuple

import numpy as np
from scipy import stats


def paired_t_test(
    metric_a: np.ndarray,
    metric_b: np.ndarray,
) -> Dict[str, float]:
    """
    配对 t 检验
    """
    a = np.asarray(metric_a).reshape(-1)
    b = np.asarray(metric_b).reshape(-1)

    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]

    if len(a) < 2:
        return {
            "t_stat": np.nan,
            "p_value": np.nan,
            "mean_diff": np.nan,
        }

    t_stat, p_value = stats.ttest_rel(a, b)
    return {
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "mean_diff": float(np.mean(a - b)),
    }


def dm_test(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    power: int = 2,
) -> Dict[str, float]:
    """
    简化版 Diebold-Mariano test
    比较两个预测序列误差是否有显著差异
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred_1 = np.asarray(y_pred_1).reshape(-1)
    y_pred_2 = np.asarray(y_pred_2).reshape(-1)

    e1 = y_true - y_pred_1
    e2 = y_true - y_pred_2

    d = np.abs(e1) ** power - np.abs(e2) ** power
    d = d[np.isfinite(d)]

    n = len(d)
    if n < 2:
        return {
            "dm_stat": np.nan,
            "p_value": np.nan,
            "loss_diff_mean": np.nan,
        }

    mean_d = np.mean(d)
    var_d = np.var(d, ddof=1)

    if var_d < 1e-12:
        return {
            "dm_stat": np.nan,
            "p_value": np.nan,
            "loss_diff_mean": float(mean_d),
        }

    dm_stat = mean_d / np.sqrt(var_d / n)
    p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))

    return {
        "dm_stat": float(dm_stat),
        "p_value": float(p_value),
        "loss_diff_mean": float(mean_d),
    }