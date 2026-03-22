from typing import Dict, List, Optional

from config import DataConfig, ModelConfig, ExperimentConfig
from evaluation import ResultCollector
from .exp_single_scenario import run_single_scenario_experiment


def run_multi_scenario_experiments(
    data_config: DataConfig,
    model_config: ModelConfig,
    experiment_config: ExperimentConfig,
) -> Dict:
    """
    跑多个市场场景 × 因子场景 × seed
    """
    collector = ResultCollector()
    detailed_results = []

    for market_scenario in experiment_config.enabled_market_scenarios:
        for factor_scenario in experiment_config.enabled_factor_scenarios:
            for seed in experiment_config.seeds:
                result = run_single_scenario_experiment(
                    data_config=data_config,
                    model_config=model_config,
                    market_scenario=market_scenario,
                    factor_scenario=factor_scenario,
                    seed=seed,
                    enabled_models=experiment_config.enabled_models,
                    prediction_head=experiment_config.prediction_head,
                )

                detailed_results.append(result)

                for model_name, model_out in result["models"].items():
                    collector.add_record(
                        model_name=model_name,
                        market_scenario=market_scenario,
                        factor_scenario=factor_scenario,
                        seed=seed,
                        metrics=model_out["metrics"],
                    )

    df_all = collector.to_dataframe()
    df_summary = collector.summary(
        by=["model_name", "market_scenario", "factor_scenario"]
    )

    return {
        "records_df": df_all,
        "summary_df": df_summary,
        "detailed_results": detailed_results,
    }
