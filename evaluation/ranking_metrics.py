from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def topk_hit_rate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k: int = 10,
) -> float:
    """
    单截面 top-k 命中率：
    预测 top-k 与真实 top-k 的重合比例
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    n = len(y_true)
    k = min(k, n)

    true_topk = set(np.argsort(y_true)[-k:])
    pred_topk = set(np.argsort(y_pred)[-k:])

    return float(len(true_topk & pred_topk) / k)


def quantile_group_returns(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_groups: int = 5,
) -> Dict[str, float]:
    """
    根据预测值分组，计算每组真实平均收益。
    """
    df = pd.DataFrame({
        "y_true": np.asarray(y_true).reshape(-1),
        "y_pred": np.asarray(y_pred).reshape(-1),
    })

    df = df.sort_values("y_pred").reset_index(drop=True)
    df["group"] = pd.qcut(df.index, q=n_groups, labels=False, duplicates="drop")

    group_ret = df.groupby("group")["y_true"].mean().to_dict()

    out = {f"group_{int(k)}_mean_return": float(v) for k, v in group_ret.items()}

    if len(group_ret) >= 2:
        out["long_short_spread"] = float(group_ret[max(group_ret.keys())] - group_ret[min(group_ret.keys())])

    return out


def monotonicity_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_groups: int = 5,
) -> float:
    """
    分组收益的单调性分数：
    用 group index 与 group mean return 的 spearman 相关衡量
    """
    df = pd.DataFrame({
        "y_true": np.asarray(y_true).reshape(-1),
        "y_pred": np.asarray(y_pred).reshape(-1),
    })

    df = df.sort_values("y_pred").reset_index(drop=True)
    df["group"] = pd.qcut(df.index, q=n_groups, labels=False, duplicates="drop")

    g = df.groupby("group")["y_true"].mean().reset_index()
    if len(g) < 2:
        return np.nan

    return float(g["group"].corr(g["y_true"], method="spearman"))


def ranking_metrics_by_time(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    time_index: np.ndarray,
    k: int = 10,
    n_groups: int = 5,
) -> Dict[str, float]:
    """
    按时间截面计算排序指标，再做平均
    """
    df = pd.DataFrame({
        "y_true": np.asarray(y_true).reshape(-1),
        "y_pred": np.asarray(y_pred).reshape(-1),
        "time": np.asarray(time_index).reshape(-1),
    })

    hit_list = []
    spread_list = []
    mono_list = []

    for _, g in df.groupby("time"):
        yt = g["y_true"].values
        yp = g["y_pred"].values

        hit_list.append(topk_hit_rate(yt, yp, k=k))

        qret = quantile_group_returns(yt, yp, n_groups=n_groups)
        spread_list.append(qret.get("long_short_spread", np.nan))

        mono_list.append(monotonicity_score(yt, yp, n_groups=n_groups))

    return {
        "topk_hit_rate_mean": float(np.nanmean(hit_list)),
        "long_short_spread_mean": float(np.nanmean(spread_list)),
        "monotonicity_score_mean": float(np.nanmean(mono_list)),
    }