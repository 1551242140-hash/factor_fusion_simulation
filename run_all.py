from pathlib import Path
from time import perf_counter

from config import BaseConfig, DataConfig, ModelConfig, ExperimentConfig
from experiments import (
    run_single_scenario_experiment,
    run_multi_scenario_experiments,
    run_robustness_experiment,
    run_mfdan_ablation_experiment,
)
from utils import (
    set_global_seed,
    get_logger,
    save_pickle,
    save_csv,
    save_json,
)


def main():
    # =========================
    # 1. configs
    # =========================
    base_config = BaseConfig()
    data_config = DataConfig()
    model_config = ModelConfig()
    experiment_config = ExperimentConfig()

    base_config.ensure_dirs()
    set_global_seed(base_config.seed)

    log_file = None
    if base_config.save_logs:
        log_file = str(base_config.output_root / "logs" / "run_all.log")

    logger = get_logger(
        name=base_config.project_name,
        level=base_config.log_level,
        log_file=log_file,
    )

    logger.info("==== Factor Fusion Simulation Start ====")
    logger.info(f"project_name={base_config.project_name}")
    logger.info(f"seed={base_config.seed}")
    try:
        import torch
        torch_available = True
    except ModuleNotFoundError:
        torch_available = False

    # 保存配置
    save_json(base_config.__dict__, base_config.output_root / "tables" / "base_config.json")
    save_json(data_config.__dict__, base_config.output_root / "tables" / "data_config.json")

    model_cfg_dict = {
        "equal_weight": model_config.equal_weight.__dict__,
        "ic_weight": model_config.ic_weight.__dict__,
        "icir_weight": model_config.icir_weight.__dict__,
        "lasso": model_config.lasso.__dict__,
        "deepfm": model_config.deepfm.__dict__,
        "mfdan_no_lstm": model_config.mfdan_no_lstm.__dict__,
    }
    save_json(model_cfg_dict, base_config.output_root / "tables" / "model_config.json")
    save_json(experiment_config.__dict__, base_config.output_root / "tables" / "experiment_config.json")

    # =========================
    # 2. single scenario demo
    # =========================
    logger.info("Running single scenario experiment...")
    single_started = perf_counter()
    single_result = run_single_scenario_experiment(
        data_config=data_config,
        model_config=model_config,
        market_scenario=data_config.market_scenario,
        factor_scenario=data_config.factor_scenario,
        seed=base_config.seed,
        enabled_models=experiment_config.enabled_models,
        prediction_head=experiment_config.prediction_head,
    )

    single_summary_rows = []
    single_fit_total_seconds = 0.0
    for model_name, model_out in single_result["models"].items():
        fit_time_seconds = float(model_out.get("fit_time_seconds", 0.0))
        single_fit_total_seconds += fit_time_seconds
        logger.info(f"{model_name} training_time_seconds={fit_time_seconds:.4f}")
        row = {
            "model_name": model_name,
            "market_scenario": data_config.market_scenario,
            "factor_scenario": data_config.factor_scenario,
            "seed": base_config.seed,
            "fit_time_seconds": fit_time_seconds,
        }
        row.update(model_out["metrics"])
        single_summary_rows.append(row)

    import pandas as pd
    single_df = pd.DataFrame(single_summary_rows)
    if base_config.save_tables:
        save_csv(single_df, base_config.output_root / "tables" / "single_scenario_summary.csv", index=False)
    if base_config.save_checkpoints:
        save_pickle(single_result, base_config.output_root / "checkpoints" / "single_scenario_result.pkl")

    logger.info(f"Single scenario experiment done. elapsed_seconds={perf_counter() - single_started:.4f}")
    logger.info(f"Single scenario total_training_time_seconds={single_fit_total_seconds:.4f}")

    # =========================
    # 3. multi scenario
    # =========================
    logger.info("Running multi-scenario experiments...")
    multi_started = perf_counter()
    multi_result = run_multi_scenario_experiments(
        data_config=data_config,
        model_config=model_config,
        experiment_config=experiment_config,
    )

    if base_config.save_tables:
        save_csv(multi_result["records_df"], base_config.output_root / "tables" / "multi_scenario_records.csv", index=False)
        save_csv(multi_result["summary_df"], base_config.output_root / "tables" / "multi_scenario_summary.csv", index=False)

    if base_config.save_checkpoints:
        save_pickle(multi_result, base_config.output_root / "checkpoints" / "multi_scenario_result.pkl")

    logger.info(f"Multi-scenario experiments done. elapsed_seconds={perf_counter() - multi_started:.4f}")

    # =========================
    # 4. robustness
    # =========================
    logger.info("Running robustness experiments...")
    robust_started = perf_counter()
    robust_result = run_robustness_experiment(
        data_config=data_config,
        model_config=model_config,
        market_scenario="baseline",
        factor_scenario="mixed",
        seeds=experiment_config.seeds[: min(3, len(experiment_config.seeds))],
        enabled_models=experiment_config.enabled_models,
        prediction_head=experiment_config.prediction_head,
    )

    if base_config.save_tables:
        save_csv(robust_result["records_df"], base_config.output_root / "tables" / "robustness_records.csv", index=False)
        save_csv(robust_result["summary_df"], base_config.output_root / "tables" / "robustness_summary.csv", index=False)

    if base_config.save_checkpoints:
        save_pickle(robust_result, base_config.output_root / "checkpoints" / "robustness_result.pkl")

    logger.info(f"Robustness experiments done. elapsed_seconds={perf_counter() - robust_started:.4f}")

    # =========================
    # 5. mfdan ablation
    # =========================
    if experiment_config.run_ablation and torch_available:
        logger.info("Running MFDAN ablation experiments...")
        ablation_started = perf_counter()
        ablation_result = run_mfdan_ablation_experiment(
            data_config=data_config,
            model_config=model_config,
            market_scenario="baseline",
            factor_scenario="mixed",
            seeds=experiment_config.seeds[: min(3, len(experiment_config.seeds))],
        )

        if base_config.save_tables:
            save_csv(ablation_result["records_df"], base_config.output_root / "tables" / "mfdan_ablation_records.csv", index=False)
            save_csv(ablation_result["summary_df"], base_config.output_root / "tables" / "mfdan_ablation_summary.csv", index=False)

        if base_config.save_checkpoints:
            save_pickle(ablation_result, base_config.output_root / "checkpoints" / "mfdan_ablation_result.pkl")

        logger.info(f"MFDAN ablation experiments done. elapsed_seconds={perf_counter() - ablation_started:.4f}")
    elif experiment_config.run_ablation and not torch_available:
        logger.info("MFDAN ablation skipped because torch is not available.")

    logger.info("==== Factor Fusion Simulation Finished ====")


if __name__ == "__main__":
    main()
