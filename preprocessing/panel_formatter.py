from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def extract_factor_columns(df: pd.DataFrame) -> List[str]:
    """
    从 panel dataframe 中抽取 factor 列名。
    默认列名格式: factor_0, factor_1, ...
    """
    factor_cols = [c for c in df.columns if c.startswith("factor_")]
    factor_cols = sorted(factor_cols, key=lambda x: int(x.split("_")[-1]))
    return factor_cols


def build_single_period_dataset(
    X: np.ndarray,
    y: np.ndarray,
    time_indices: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    构建单期样本数据，适用于：
    - equal weight
    - ic weight / icir weight
    - lasso
    - deepfm

    输入:
        X: [T, N, K]
        y: [T, N]
        time_indices: 选择哪些时间点作为样本

    输出:
        features_2d: [n_samples, K]
        target_1d: [n_samples]
        sample_time_index: [n_samples]
    """
    if X.ndim != 3:
        raise ValueError(f"X must be [T, N, K], got {X.shape}")
    if y.ndim != 2:
        raise ValueError(f"y must be [T, N], got {y.shape}")

    T, N, K = X.shape

    if time_indices is None:
        time_indices = np.arange(T)

    features = []
    targets = []
    sample_times = []

    for t in time_indices:
        xt = X[t]          # [N, K]
        yt = y[t]          # [N]
        features.append(xt)
        targets.append(yt)
        sample_times.append(np.full(N, t))

    features_2d = np.vstack(features)                   # [n_samples, K]
    target_1d = np.concatenate(targets, axis=0)         # [n_samples]
    sample_time_index = np.concatenate(sample_times)    # [n_samples]

    return features_2d, target_1d, sample_time_index


def build_window_dataset(
    X: np.ndarray,
    y: np.ndarray,
    lookback: int,
    time_indices: Optional[Sequence[int]] = None,
    flatten: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    构建窗口样本，适用于 MFDAN no LSTM 这种需要时间窗口输入的模型。

    输入:
        X: [T, N, K]
        y: [T, N]
        lookback: 时间窗口长度
        time_indices:
            表示“预测时点”的索引集合。
            对每个 t，会取 X[t-lookback+1:t+1] 作为输入，y[t] 作为标签。
        flatten:
            True  -> 输出 [samples, lookback*K]
            False -> 输出 [samples, lookback, K]

    输出:
        window_x: [n_samples, lookback, K] 或 [n_samples, lookback*K]
        target_y: [n_samples]
        sample_info: [n_samples, 2]，每行是 [time, asset]
    """
    if X.ndim != 3:
        raise ValueError(f"X must be [T, N, K], got {X.shape}")
    if y.ndim != 2:
        raise ValueError(f"y must be [T, N], got {y.shape}")
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    T, N, K = X.shape

    if time_indices is None:
        time_indices = np.arange(lookback - 1, T)

    windows = []
    targets = []
    sample_info = []

    for t in time_indices:
        if t - lookback + 1 < 0:
            continue

        x_window = X[t - lookback + 1:t + 1]    # [lookback, N, K]

        for i in range(N):
            xi = x_window[:, i, :]              # [lookback, K]
            yi = y[t, i]

            if flatten:
                windows.append(xi.reshape(-1))
            else:
                windows.append(xi)

            targets.append(yi)
            sample_info.append([t, i])

    window_x = np.asarray(windows, dtype=float)
    target_y = np.asarray(targets, dtype=float)
    sample_info = np.asarray(sample_info, dtype=int)

    return window_x, target_y, sample_info


def build_train_valid_test_arrays(
    X: np.ndarray,
    y: np.ndarray,
    splits: Dict[str, np.ndarray],
    lookback: int,
    model_type: str,
) -> Dict[str, np.ndarray]:
    """
    根据模型类型构建 train/valid/test 数组。

    model_type:
        - "single_period": 输出二维特征，适合传统横截面融合方法
        - "window": 输出三维窗口特征，适合 MFDAN no LSTM
    """
    train_idx = splits["train_idx"]
    valid_idx = splits["valid_idx"]
    test_idx = splits["test_idx"]

    out = {}

    if model_type == "single_period":
        x_train, y_train, t_train = build_single_period_dataset(X, y, train_idx)
        x_valid, y_valid, t_valid = build_single_period_dataset(X, y, valid_idx)
        x_test, y_test, t_test = build_single_period_dataset(X, y, test_idx)

        out["x_train"] = x_train
        out["y_train"] = y_train
        out["time_train"] = t_train

        out["x_valid"] = x_valid
        out["y_valid"] = y_valid
        out["time_valid"] = t_valid

        out["x_test"] = x_test
        out["y_test"] = y_test
        out["time_test"] = t_test
        return out

    if model_type == "window":
        # 为了保证 lookback 完整，valid/test 的起点可以向前借历史，但标签时间仍属于对应集合
        train_time_idx = train_idx[train_idx >= lookback - 1]
        valid_time_idx = valid_idx[valid_idx >= lookback - 1]
        test_time_idx = test_idx[test_idx >= lookback - 1]

        x_train, y_train, info_train = build_window_dataset(
            X=X, y=y, lookback=lookback, time_indices=train_time_idx, flatten=False
        )
        x_valid, y_valid, info_valid = build_window_dataset(
            X=X, y=y, lookback=lookback, time_indices=valid_time_idx, flatten=False
        )
        x_test, y_test, info_test = build_window_dataset(
            X=X, y=y, lookback=lookback, time_indices=test_time_idx, flatten=False
        )

        out["x_train"] = x_train
        out["y_train"] = y_train
        out["info_train"] = info_train

        out["x_valid"] = x_valid
        out["y_valid"] = y_valid
        out["info_valid"] = info_valid

        out["x_test"] = x_test
        out["y_test"] = y_test
        out["info_test"] = info_test
        return out

    raise ValueError(f"Unsupported model_type: {model_type}")


def panel_df_to_3d_arrays(
    df: pd.DataFrame,
    time_col: str = "time",
    asset_col: str = "asset",
    target_col: str = "target_return",
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray]:
    """
    把 panel dataframe 转回 3D 数组。

    输出:
        X: [T, N, K]
        y: [T, N]
        factor_cols: 因子列名
        unique_times
        unique_assets
    """
    factor_cols = extract_factor_columns(df)
    unique_times = np.sort(df[time_col].unique())
    unique_assets = np.sort(df[asset_col].unique())

    T = len(unique_times)
    N = len(unique_assets)
    K = len(factor_cols)

    time_to_idx = {t: idx for idx, t in enumerate(unique_times)}
    asset_to_idx = {a: idx for idx, a in enumerate(unique_assets)}

    X = np.full((T, N, K), np.nan, dtype=float)
    y = np.full((T, N), np.nan, dtype=float)

    for row in df.itertuples(index=False):
        t = getattr(row, time_col)
        a = getattr(row, asset_col)
        ti = time_to_idx[t]
        ai = asset_to_idx[a]

        y[ti, ai] = getattr(row, target_col)
        for k, col in enumerate(factor_cols):
            X[ti, ai, k] = getattr(row, col)

    return X, y, factor_cols, unique_times, unique_assets