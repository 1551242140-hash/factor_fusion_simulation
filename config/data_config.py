from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class DataConfig:
    """
    模拟数据配置。
    核心目标：生成 [time, asset, factor] 面板数据以及下一期收益标签。
    """

    # 基本维度
    n_assets: int = 100  # 从 500 减小到 100
    n_periods: int = 240 # 从 480 减小到 240
    n_factors: int = 40

    # 时间设定
    lookback: int = 12
    prediction_horizon: int = 1

    # 数据切分
    train_ratio: float = 0.6
    valid_ratio: float = 0.2
    test_ratio: float = 0.2

    # 真实有效因子结构
    n_true_factors: int = 10
    n_noise_factors: int = 16
    n_redundant_factors: int = 4
    n_nonlinear_factors: int = 10

    # 因子统计性质
    factor_mean: float = 0.0
    factor_std: float = 1.0
    cross_sectional_std: float = 1.0

    # 收益生成参数
    base_return_noise_std: float = 0.03
    idiosyncratic_noise_std: float = 0.05
    market_noise_std: float = 0.02

    # 因子有效性参数
    factor_signal_strength: float = 0.08
    nonlinear_signal_strength: float = 0.05
    interaction_signal_strength: float = 0.03

    # 因子相关性
    factor_corr_strength: float = 0.6
    redundant_factor_noise_std: float = 0.05

    # 时变设定
    time_varying_beta: bool = True
    beta_drift_std: float = 0.01
    factor_decay: float = 0.98

    # 市场状态切换
    regime_type: str = "stationary"
    regime_switch_prob: float = 0.05
    bull_mean_shift: float = 0.03
    bear_mean_shift: float = -0.03
    high_vol_multiplier: float = 2.0

    # 噪声分布
    noise_type: str = "gaussian"  # gaussian / student_t / heteroskedastic / jump
    student_t_df: int = 5
    jump_prob: float = 0.03
    jump_scale: float = 0.10

    # 缺失与异常
    missing_rate: float = 0.0
    outlier_rate: float = 0.0
    outlier_scale: float = 5.0

    # 预留场景标签
    market_scenario: str = "baseline"
    factor_scenario: str = "mixed"

    # 列名
    time_col: str = "time"
    asset_col: str = "asset"
    target_col: str = "target_return"

    def __post_init__(self) -> None:
        total = self.train_ratio + self.valid_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-8:
            raise ValueError(
                f"train_ratio + valid_ratio + test_ratio must equal 1.0, got {total:.6f}"
            )

        if self.n_true_factors + self.n_noise_factors + self.n_redundant_factors + self.n_nonlinear_factors != self.n_factors:
            raise ValueError(
                "n_true_factors + n_noise_factors + n_redundant_factors + "
                "n_nonlinear_factors must equal n_factors"
            )

        if self.lookback < 1:
            raise ValueError("lookback must be >= 1")

        if self.prediction_horizon < 1:
            raise ValueError("prediction_horizon must be >= 1")
