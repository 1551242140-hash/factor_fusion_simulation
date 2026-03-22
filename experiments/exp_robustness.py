from copy import deepcopy
from typing import Dict, List, Optional

from config import DataConfig, ModelConfig
from evaluation import ResultCollector
from .exp_single_scenario import run_single_scenario_experiment


def run_robustness_experiment(
    data_config: DataConfig,
    model_config: ModelConfig,
    market_scenario: str = "baseline",
    factor_scenario: str = "mixed",
    seeds: Optional[List[int]] = None,
    n_assets_grid: Optional[List[int]] = None,
    n_periods_grid: Optional[List[int]] = None,
    n_factors_grid: Optional[List[int]] = None,
    noise_std_grid: Optional[List[float]] = None,
    corr_strength_grid: Optional[List[float]] = None,
    enabled_models: Optional[List[str]] = None,
    prediction_head: str = "native",
) -> Dict:
    """
    鲁棒性实验：
    改变 N / T / K / 噪声 / 共线性强度
    """
    seeds = seeds or [42, 52, 62]
    n_assets_grid = n_assets_grid or [100, 200, 400]
    n_periods_grid = n_periods_grid or [120, 240, 480]
    n_factors_grid = n_factors_grid or [10, 20, 40]
    noise_std_grid = noise_std_grid or [0.01, 0.03, 0.06]
    corr_strength_grid = corr_strength_grid or [0.2, 0.6, 0.9]

    collector = ResultCollector()
    detailed_results = []

    # 1) N grid
    for val in n_assets_grid:
        for seed in seeds:
            cfg = deepcopy(data_config)
            cfg.n_assets = val
            result = run_single_scenario_experiment(
                data_config=cfg,
                model_config=model_config,
                market_scenario=market_scenario,
                factor_scenario=factor_scenario,
                seed=seed,
                enabled_models=enabled_models,
                prediction_head=prediction_head,
            )
            detailed_results.append(result)
            for model_name, model_out in result["models"].items():
                collector.add_record(
                    model_name=model_name,
                    market_scenario=market_scenario,
                    factor_scenario=factor_scenario,
                    seed=seed,
                    metrics=model_out["metrics"],
                    extra_info={"robustness_dim": "n_assets", "robustness_value": val},
                )

    # 2) T grid
    for val in n_periods_grid:
        for seed in seeds:
            cfg = deepcopy(data_config)
            cfg.n_periods = val
            result = run_single_scenario_experiment(
                data_config=cfg,
                model_config=model_config,
                market_scenario=market_scenario,
                factor_scenario=factor_scenario,
                seed=seed,
                enabled_models=enabled_models,
                prediction_head=prediction_head,
            )
            detailed_results.append(result)
            for model_name, model_out in result["models"].items():
                collector.add_record(
                    model_name=model_name,
                    market_scenario=market_scenario,
                    factor_scenario=factor_scenario,
                    seed=seed,
                    metrics=model_out["metrics"],
                    extra_info={"robustness_dim": "n_periods", "robustness_value": val},
                )

    # 3) K grid
    for val in n_factors_grid:
        for seed in seeds:
            cfg = deepcopy(data_config)
            cfg.n_factors = val

            # 让组成之和仍等于 n_factors
            cfg.n_true_factors = max(2, val // 4)
            cfg.n_noise_factors = max(2, val // 2)
            cfg.n_redundant_factors = max(1, val // 5)
            cfg.n_nonlinear_factors = val - (
                cfg.n_true_factors + cfg.n_noise_factors + cfg.n_redundant_factors
            )
            if cfg.n_nonlinear_factors < 0:
                cfg.n_nonlinear_factors = 0
                rest = val - cfg.n_true_factors - cfg.n_noise_factors
                cfg.n_redundant_factors = max(0, rest)

            result = run_single_scenario_experiment(
                data_config=cfg,
                model_config=model_config,
                market_scenario=market_scenario,
                factor_scenario=factor_scenario,
                seed=seed,
                enabled_models=enabled_models,
                prediction_head=prediction_head,
            )
            detailed_results.append(result)
            for model_name, model_out in result["models"].items():
                collector.add_record(
                    model_name=model_name,
                    market_scenario=market_scenario,
                    factor_scenario=factor_scenario,
                    seed=seed,
                    metrics=model_out["metrics"],
                    extra_info={"robustness_dim": "n_factors", "robustness_value": val},
                )

    # 4) 噪声强度
    for val in noise_std_grid:
        for seed in seeds:
            cfg = deepcopy(data_config)
            cfg.base_return_noise_std = val
            cfg.idiosyncratic_noise_std = val
            result = run_single_scenario_experiment(
                data_config=cfg,
                model_config=model_config,
                market_scenario=market_scenario,
                factor_scenario=factor_scenario,
                seed=seed,
                enabled_models=enabled_models,
                prediction_head=prediction_head,
            )
            detailed_results.append(result)
            for model_name, model_out in result["models"].items():
                collector.add_record(
                    model_name=model_name,
                    market_scenario=market_scenario,
                    factor_scenario=factor_scenario,
                    seed=seed,
                    metrics=model_out["metrics"],
                    extra_info={"robustness_dim": "noise_std", "robustness_value": val},
                )

    # 5) 共线性强度
    for val in corr_strength_grid:
        for seed in seeds:
            cfg = deepcopy(data_config)
            cfg.factor_corr_strength = val
            result = run_single_scenario_experiment(
                data_config=cfg,
                model_config=model_config,
                market_scenario=market_scenario,
                factor_scenario="collinear",
                seed=seed,
                enabled_models=enabled_models,
                prediction_head=prediction_head,
            )
            detailed_results.append(result)
            for model_name, model_out in result["models"].items():
                collector.add_record(
                    model_name=model_name,
                    market_scenario=market_scenario,
                    factor_scenario="collinear",
                    seed=seed,
                    metrics=model_out["metrics"],
                    extra_info={"robustness_dim": "factor_corr_strength", "robustness_value": val},
                )

    return {
        "records_df": collector.to_dataframe(),
        "summary_df": collector.summary(
            by=["model_name", "robustness_dim", "robustness_value"]
        ),
        "detailed_results": detailed_results,
    }
