from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import load_pickle


OUTPUT_ROOT = Path("outputs")
TABLE_DIR = OUTPUT_ROOT / "tables"
CKPT_DIR = OUTPUT_ROOT / "checkpoints"
FIG_DIR = OUTPUT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# I/O
# =========================
def load_table(filename: str) -> pd.DataFrame:
    path = TABLE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def try_load_pickle(filename: str):
    path = CKPT_DIR / filename
    if not path.exists():
        return None
    return load_pickle(path)


def save_figure(name: str, dpi: int = 150):
    path = FIG_DIR / f"{name}.png"
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"[Saved] {path}")


# =========================
# Helpers
# =========================
def _find_metric_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _group_mean_std(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
) -> pd.DataFrame:
    out = (
        df.groupby(group_col)[metric_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    return out


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = pd.Series(np.asarray(x).reshape(-1))
    y = pd.Series(np.asarray(y).reshape(-1))
    if len(x) < 2:
        return np.nan
    return float(x.corr(y, method="spearman"))


def _compute_cs_ic_series(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    time_index: np.ndarray,
) -> pd.DataFrame:
    df = pd.DataFrame({
        "y_true": np.asarray(y_true).reshape(-1),
        "y_pred": np.asarray(y_pred).reshape(-1),
        "time": np.asarray(time_index).reshape(-1),
    })

    rows = []
    for t, g in df.groupby("time"):
        ic = _safe_spearman(g["y_true"].values, g["y_pred"].values)
        rows.append({"time": t, "cs_spearman_ic": ic})

    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def _compute_long_short_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    time_index: np.ndarray,
    n_groups: int = 5,
) -> pd.DataFrame:
    df = pd.DataFrame({
        "y_true": np.asarray(y_true).reshape(-1),
        "y_pred": np.asarray(y_pred).reshape(-1),
        "time": np.asarray(time_index).reshape(-1),
    })

    rows = []
    for t, g in df.groupby("time"):
        g = g.sort_values("y_pred").reset_index(drop=True)

        try:
            g["group"] = pd.qcut(g.index, q=n_groups, labels=False, duplicates="drop")
        except ValueError:
            continue

        grp = g.groupby("group")["y_true"].mean()
        if len(grp) < 2:
            continue

        short_ret = float(grp.iloc[0])
        long_ret = float(grp.iloc[-1])
        ls_ret = long_ret - short_ret

        rows.append({
            "time": t,
            "long_ret": long_ret,
            "short_ret": short_ret,
            "long_short_ret": ls_ret,
        })

    out = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    if not out.empty:
        out["cum_long_short"] = out["long_short_ret"].cumsum()
        out["cum_long"] = out["long_ret"].cumsum()
        out["cum_short"] = out["short_ret"].cumsum()
    return out


# =========================
# Plot 1: model comparison
# =========================
def plot_model_bar_with_error(
    records_df: pd.DataFrame,
    metric_col: str,
    group_col: str = "model_name",
    title: Optional[str] = None,
    higher_is_better: bool = True,
    fig_name: Optional[str] = None,
):
    stat = _group_mean_std(records_df, group_col=group_col, metric_col=metric_col)
    stat = stat.sort_values("mean", ascending=not higher_is_better)

    plt.figure(figsize=(10, 5))
    plt.bar(
        stat[group_col].astype(str),
        stat["mean"].values,
        yerr=stat["std"].fillna(0.0).values,
        capsize=4,
    )
    plt.xticks(rotation=30)
    plt.ylabel(metric_col)
    plt.title(title or f"{metric_col} by model")
    plt.tight_layout()

    save_figure(fig_name or f"model_bar_{metric_col}")
    plt.close()


# =========================
# Plot 2: IC series
# =========================
def plot_ic_time_series(
    cs_ic_df: pd.DataFrame,
    title: str = "Cross-sectional IC Time Series",
    fig_name: str = "ic_time_series",
):
    if cs_ic_df.empty:
        print("Skip plot_ic_time_series: empty dataframe")
        return

    plt.figure(figsize=(10, 4))
    plt.plot(cs_ic_df["time"].values, cs_ic_df["cs_spearman_ic"].values, label="IC")
    plt.axhline(0.0, linestyle="--")

    rolling = cs_ic_df["cs_spearman_ic"].rolling(window=12, min_periods=3).mean()
    plt.plot(cs_ic_df["time"].values, rolling.values, label="12-period rolling mean")

    plt.xlabel("time")
    plt.ylabel("cs_spearman_ic")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    save_figure(fig_name)
    plt.close()


# =========================
# Plot 3: long-short curve
# =========================
def plot_long_short_curve(
    ls_df: pd.DataFrame,
    title: str = "Long-Short Cumulative Return",
    fig_name: str = "long_short_curve",
):
    if ls_df.empty:
        print("Skip plot_long_short_curve: empty dataframe")
        return

    plt.figure(figsize=(10, 4))
    plt.plot(ls_df["time"].values, ls_df["cum_long_short"].values, label="long-short")
    plt.plot(ls_df["time"].values, ls_df["cum_long"].values, label="long")
    plt.plot(ls_df["time"].values, ls_df["cum_short"].values, label="short")

    plt.xlabel("time")
    plt.ylabel("cumulative return")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    save_figure(fig_name)
    plt.close()


# =========================
# Plot 4: attention heatmaps
# =========================
def plot_attention_heatmap(
    attention: np.ndarray,
    sample_idx: int = 0,
    title: str = "Attention Heatmap",
    fig_name: str = "attention_heatmap",
):
    attention = np.asarray(attention)
    if attention.ndim != 3:
        raise ValueError(f"attention must be [B, L, K], got {attention.shape}")

    if sample_idx >= attention.shape[0]:
        raise ValueError(f"sample_idx out of range: {sample_idx} >= {attention.shape[0]}")

    mat = attention[sample_idx]

    plt.figure(figsize=(8, 5))
    plt.imshow(mat, aspect="auto")
    plt.colorbar()
    plt.xlabel("factor")
    plt.ylabel("lookback step")
    plt.title(title)
    plt.tight_layout()

    save_figure(fig_name)
    plt.close()


def plot_mean_attention_bar(
    attention: np.ndarray,
    mode: str = "factor",
    title: str = "Mean Attention",
    fig_name: str = "mean_attention",
):
    attention = np.asarray(attention)
    if attention.ndim != 3:
        raise ValueError(f"attention must be [B, L, K], got {attention.shape}")

    if mode == "factor":
        vals = attention.mean(axis=(0, 1))
        xlabel = "factor"
    elif mode == "time":
        vals = attention.mean(axis=(0, 2))
        xlabel = "time"
    else:
        raise ValueError("mode must be 'factor' or 'time'")

    plt.figure(figsize=(10, 4))
    plt.bar(np.arange(len(vals)), vals)
    plt.xlabel(xlabel)
    plt.ylabel("mean attention")
    plt.title(title)
    plt.tight_layout()

    save_figure(fig_name)
    plt.close()


# =========================
# Plot 5: robustness curves
# =========================
def plot_robustness_curve(
    records_df: pd.DataFrame,
    robustness_dim: str,
    metric_col: str,
    title: Optional[str] = None,
    fig_name: Optional[str] = None,
):
    sub = records_df[records_df["robustness_dim"] == robustness_dim].copy()
    if sub.empty:
        print(f"Skip robustness plot: no data for {robustness_dim}")
        return

    stat = (
        sub.groupby(["model_name", "robustness_value"])[metric_col]
        .agg(["mean", "std"])
        .reset_index()
    )

    plt.figure(figsize=(10, 5))
    for model_name, g in stat.groupby("model_name"):
        g = g.sort_values("robustness_value")
        plt.errorbar(
            g["robustness_value"].values,
            g["mean"].values,
            yerr=g["std"].fillna(0.0).values,
            marker="o",
            capsize=3,
            label=model_name,
        )

    plt.xlabel(robustness_dim)
    plt.ylabel(metric_col)
    plt.title(title or f"Robustness Curve: {metric_col} vs {robustness_dim}")
    plt.legend()
    plt.tight_layout()

    save_figure(fig_name or f"robustness_{robustness_dim}_{metric_col}")
    plt.close()


# =========================
# Analyses
# =========================
def analyze_model_comparison():
    records_path = TABLE_DIR / "multi_scenario_records.csv"
    if not records_path.exists():
        print(f"Skip model comparison: {records_path} not found")
        return

    df = pd.read_csv(records_path)

    if "cs_spearman_ic_std" in df.columns and "cs_spearman_ic_mean" in df.columns:
        df["cs_spearman_ic_ir"] = df["cs_spearman_ic_mean"] / (df["cs_spearman_ic_std"] + 1e-8)
    
    metrics_to_plot = []
    for m in ["cs_spearman_ic_ir", "cs_spearman_ic_mean", "cs_spearman_ic_std"]:
        if m in df.columns:
            metrics_to_plot.append(m)
            
    if not metrics_to_plot:
        # Fallback to older metrics
        fallback_col = _find_metric_col(df, ["cs_spearman_ic_mean", "cs_pearson_ic_mean"])
        if fallback_col:
            metrics_to_plot.append(fallback_col)
        else:
            print("Skip model comparison: no target metric column found")
            return
            
    for metric in metrics_to_plot:
            higher_is_better = metric != "cs_spearman_ic_std"
            plot_model_bar_with_error(
                records_df=df,
                metric_col=metric,
                title=f"Model Comparison ({metric})",
                higher_is_better=higher_is_better,
                fig_name=f"model_comparison_{metric}",
            )


def analyze_ic_series():
    ckpt = try_load_pickle("single_scenario_result.pkl")
    if ckpt is None:
        print("Skip IC series: outputs/checkpoints/single_scenario_result.pkl not found")
        return

    if "mfdan_no_lstm" not in ckpt["models"]:
        print("Skip IC series: mfdan_no_lstm not found in checkpoint")
        return

    model_out = ckpt["models"]["mfdan_no_lstm"]
    cs_ic_df = _compute_cs_ic_series(
        y_true=model_out["y_true"],
        y_pred=model_out["y_pred"],
        time_index=model_out["time_index"],
    )

    plot_ic_time_series(
        cs_ic_df,
        title="MFDAN Cross-sectional IC Time Series",
        fig_name="mfdan_ic_time_series",
    )


def analyze_long_short_curve():
    ckpt = try_load_pickle("single_scenario_result.pkl")
    if ckpt is None:
        print("Skip long-short curve: outputs/checkpoints/single_scenario_result.pkl not found")
        return

    if "mfdan_no_lstm" not in ckpt["models"]:
        print("Skip long-short curve: mfdan_no_lstm not found in checkpoint")
        return

    model_out = ckpt["models"]["mfdan_no_lstm"]
    ls_df = _compute_long_short_curve(
        y_true=model_out["y_true"],
        y_pred=model_out["y_pred"],
        time_index=model_out["time_index"],
        n_groups=5,
    )

    plot_long_short_curve(
        ls_df,
        title="MFDAN Long-Short Cumulative Return",
        fig_name="mfdan_long_short_curve",
    )


def analyze_attention():
    ckpt = try_load_pickle("single_scenario_result.pkl")
    if ckpt is None:
        print("Skip attention heatmap: outputs/checkpoints/single_scenario_result.pkl not found")
        return

    if "mfdan_no_lstm" not in ckpt["models"]:
        print("Skip attention heatmap: mfdan_no_lstm not found in checkpoint")
        return

    model_out = ckpt["models"]["mfdan_no_lstm"]
    attention_outputs = model_out.get("attention_outputs", None)
    if not attention_outputs:
        print("Skip attention heatmap: attention_outputs not found")
        return

    factor_weights = attention_outputs.get("factor_weights", None)
    time_weights = attention_outputs.get("time_weights", None)

    if factor_weights is not None:
        plot_attention_heatmap(
            factor_weights,
            sample_idx=0,
            title="Factor Attention Heatmap",
            fig_name="factor_attention_heatmap",
        )
        plot_mean_attention_bar(
            factor_weights,
            mode="factor",
            title="Mean Factor Attention",
            fig_name="mean_factor_attention",
        )

    if time_weights is not None:
        plot_attention_heatmap(
            time_weights,
            sample_idx=0,
            title="Time Attention Heatmap",
            fig_name="time_attention_heatmap",
        )
        plot_mean_attention_bar(
            time_weights,
            mode="time",
            title="Mean Time Attention",
            fig_name="mean_time_attention",
        )


def analyze_robustness():
    records_path = TABLE_DIR / "robustness_records.csv"
    if not records_path.exists():
        print(f"Skip robustness curves: {records_path} not found")
        return

    df = pd.read_csv(records_path)
    
    if "cs_spearman_ic_std" in df.columns and "cs_spearman_ic_mean" in df.columns:
        df["cs_spearman_ic_ir"] = df["cs_spearman_ic_mean"] / (df["cs_spearman_ic_std"] + 1e-8)

    metrics_to_plot = []
    for m in ["cs_spearman_ic_ir", "cs_spearman_ic_mean", "cs_spearman_ic_std"]:
        if m in df.columns:
            metrics_to_plot.append(m)
            
    if not metrics_to_plot:
        print("Skip robustness curves: no target metric column found")
        return

    robustness_dims = sorted(df["robustness_dim"].dropna().unique())
    for robustness_dim in robustness_dims:
        for metric in metrics_to_plot:
            plot_robustness_curve(
                records_df=df,
                robustness_dim=robustness_dim,
                metric_col=metric,
                title=f"Robustness: {metric} vs {robustness_dim}",
                fig_name=f"robustness_{robustness_dim}_{metric}",
            )


def main():
    print("==== Analysis Start ====")
    analyze_model_comparison()
    analyze_ic_series()
    analyze_long_short_curve()
    analyze_attention()
    analyze_robustness()
    print("==== Analysis Finished ====")


if __name__ == "__main__":
    main()