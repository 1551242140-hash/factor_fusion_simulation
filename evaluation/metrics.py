from typing import Dict, Optional

import numpy as np
import pandas as pd


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))


def pearson_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) < 2:
        return np.nan
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return np.nan

    return float(np.corrcoef(y_true, y_pred)[0, 1])


def spearman_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) < 2:
        return np.nan

    from scipy.stats import spearmanr
    res = spearmanr(y_true, y_pred)
    return float(res[0])


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    true_sign = np.sign(y_true)
    pred_sign = np.sign(y_pred)
    return float(np.mean(true_sign == pred_sign))


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    return {
        "mse": mse(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "pearson_ic": pearson_ic(y_true, y_pred),
        "spearman_ic": spearman_ic(y_true, y_pred),
        "directional_accuracy": directional_accuracy(y_true, y_pred),
    }


def cross_sectional_metrics_by_time(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    time_index: np.ndarray,
) -> Dict[str, float]:
    """
    按时间截面计算 IC，再做时序平均。
    输入:
        y_true: [n_samples]
        y_pred: [n_samples]
        time_index: [n_samples]
    """
    df = pd.DataFrame({
        "y_true": np.asarray(y_true).reshape(-1),
        "y_pred": np.asarray(y_pred).reshape(-1),
        "time": np.asarray(time_index).reshape(-1),
    })

    pearson_list = []
    spearman_list = []
    da_list = []

    for _, g in df.groupby("time"):
        yt = g["y_true"].values
        yp = g["y_pred"].values

        pearson_list.append(pearson_ic(yt, yp))
        spearman_list.append(spearman_ic(yt, yp))
        da_list.append(directional_accuracy(yt, yp))

    return {
        "cs_pearson_ic_mean": float(np.nanmean(pearson_list)),
        "cs_pearson_ic_std": float(np.nanstd(pearson_list)),
        "cs_spearman_ic_mean": float(np.nanmean(spearman_list)),
        "cs_spearman_ic_std": float(np.nanstd(spearman_list)),
        "cs_directional_accuracy_mean": float(np.nanmean(da_list)),
    }