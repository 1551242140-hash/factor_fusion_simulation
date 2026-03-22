from dataclasses import dataclass, field
from typing import List


@dataclass
class ExperimentConfig:
    """
    实验控制配置。
    """

    # 执行哪些模型
    enabled_models: List[str] = field(
        default_factory=lambda: [
            "equal_weight",
            "ic_weight",
            "icir_weight",
            "lasso",
            "deepfm",
            "mfdan_no_lstm",
        ]
    )

    # 执行哪些场景
    enabled_market_scenarios: List[str] = field(
        default_factory=lambda: [
            "baseline",
            "regime_switch",
        ]
    )
    enabled_factor_scenarios: List[str] = field(
        default_factory=lambda: [
            "stable_signal",
            "collinear",
            "time_varying_signal",
            "nonlinear_signal",
        ]
    )

    prediction_head: str = "linear"

    # 重复实验
    n_seeds: int = 3  # 从 5 减小到 3
    seeds: List[int] = field(default_factory=lambda: [42, 52, 62])

    # 滚动评估
    use_rolling_evaluation: bool = True
    rolling_window: int = 60
    step_size: int = 1
    refit_frequency: int = 12

    # 输出与记录
    save_predictions: bool = True
    save_model_weights: bool = False
    save_attention_weights: bool = True
    save_intermediate_data: bool = False

    # 评估指标
    metrics: List[str] = field(
        default_factory=lambda: [
            "mse",
            "rmse",
            "mae",
            "pearson_ic",
            "spearman_ic",
            "directional_accuracy",
        ]
    )

    # 消融实验
    run_ablation: bool = True
    ablation_items: List[str] = field(
        default_factory=lambda: [
            "remove_factor_attention",
            "remove_time_attention",
            "replace_dual_attention_with_mean_pooling",
        ]
    )

    def __post_init__(self) -> None:
        if self.n_seeds != len(self.seeds):
            raise ValueError(
                f"n_seeds ({self.n_seeds}) must equal len(seeds) ({len(self.seeds)})"
            )

        if self.use_rolling_evaluation and self.rolling_window <= 1:
            raise ValueError("rolling_window must be > 1 when use_rolling_evaluation=True")
