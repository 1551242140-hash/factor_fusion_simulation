from copy import deepcopy
from time import perf_counter
from typing import Dict, Optional

import numpy as np
from sklearn.linear_model import LinearRegression
try:
    import torch
except ModuleNotFoundError:
    torch = None

from config import DataConfig, ModelConfig
from data import SyntheticDataGenerator
from preprocessing import (
    cross_sectional_winsorize_panel,
    cross_sectional_zscore,
    build_train_valid_test_arrays,
)
from evaluation import (
    regression_metrics,
    cross_sectional_metrics_by_time,
    ranking_metrics_by_time,
)

from models.baselines.equal_weight import EqualWeightModel
from models.baselines.ic_weight import ICWeightModel
from models.baselines.icir_weight import ICIRWeightModel
from models.baselines.lasso_model import LassoModel
try:
    from models.baselines.deepfm_model import DeepFMModel
except ModuleNotFoundError:
    DeepFMModel = None
try:
    from models.mfdan.mfdan_no_lstm import MFDANNoLSTMModel
except ModuleNotFoundError:
    MFDANNoLSTMModel = None


def _preprocess_panel(X: np.ndarray) -> np.ndarray:
    X = cross_sectional_winsorize_panel(X, lower_q=0.01, upper_q=0.99)
    X = cross_sectional_zscore(X)
    return X


def _build_model(model_name: str, model_config: ModelConfig):
    if model_name == "equal_weight":
        return EqualWeightModel(config=model_config.equal_weight)
    if model_name == "ic_weight":
        return ICWeightModel(config=model_config.ic_weight)
    if model_name == "icir_weight":
        return ICIRWeightModel(config=model_config.icir_weight)
    if model_name == "lasso":
        return LassoModel(config=model_config.lasso)
    if model_name == "deepfm":
        if DeepFMModel is None:
            raise ModuleNotFoundError("deepfm requires torch. Install torch or remove deepfm from enabled_models.")
        return DeepFMModel(config=model_config.deepfm)
    if model_name == "mfdan_no_lstm":
        if MFDANNoLSTMModel is None:
            raise ModuleNotFoundError("mfdan_no_lstm requires torch. Install torch or remove mfdan_no_lstm from enabled_models.")
        return MFDANNoLSTMModel(config=model_config.mfdan_no_lstm)

    raise ValueError(f"Unsupported model_name: {model_name}")


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    time_index: np.ndarray,
    topk: int = 10,
    n_groups: int = 5,
) -> Dict[str, float]:
    out = {}
    out.update(regression_metrics(y_true, y_pred))
    out.update(cross_sectional_metrics_by_time(y_true, y_pred, time_index))
    out.update(ranking_metrics_by_time(y_true, y_pred, time_index, k=topk, n_groups=n_groups))
    return out


def run_single_scenario_experiment(
    data_config: DataConfig,
    model_config: ModelConfig,
    market_scenario: str,
    factor_scenario: str,
    seed: int = 42,
    enabled_models: Optional[list] = None,
    prediction_head: str = "native",
) -> Dict:
    """
    在单一 market/factor 场景下，跑所有模型。
    """
    enabled_models = enabled_models or [
        "equal_weight",
        "ic_weight",
        "icir_weight",
        "lasso",
        "deepfm",
        "mfdan_no_lstm",
    ]
    if DeepFMModel is None and "deepfm" in enabled_models:
        enabled_models = [m for m in enabled_models if m != "deepfm"]
    if MFDANNoLSTMModel is None and "mfdan_no_lstm" in enabled_models:
        enabled_models = [m for m in enabled_models if m != "mfdan_no_lstm"]

    generator = SyntheticDataGenerator(config=data_config, seed=seed)
    data_dict = generator.generate(
        market_scenario=market_scenario,
        factor_scenario=factor_scenario,
    )

    X = data_dict["X"]
    y = data_dict["y"]
    splits = data_dict["splits"]

    X = _preprocess_panel(X)

    arrays_window = build_train_valid_test_arrays(
        X=X,
        y=y,
        splits=splits,
        lookback=data_config.lookback,
        model_type="window",
    )
    x_train_last = arrays_window["x_train"][:, -1, :]
    x_valid_last = arrays_window["x_valid"][:, -1, :]
    x_test_last = arrays_window["x_test"][:, -1, :]
    t_train = arrays_window["info_train"][:, 0]
    t_valid = arrays_window["info_valid"][:, 0]
    t_test = arrays_window["info_test"][:, 0]

    results = {
        "meta": {
            "market_scenario": market_scenario,
            "factor_scenario": factor_scenario,
            "seed": seed,
        },
        "models": {},
        "raw_data": data_dict,
    }

    for model_name in enabled_models:
        model = _build_model(model_name, model_config)

        if prediction_head == "linear":
            if model_name == "mfdan_no_lstm":
                fit_started = perf_counter()
                model.fit(
                    x_train=arrays_window["x_train"],
                    y_train=arrays_window["y_train"],
                    x_valid=arrays_window["x_valid"],
                    y_valid=arrays_window["y_valid"],
                )
                fit_time_seconds = perf_counter() - fit_started

                w_train = model.get_factor_weights(arrays_window["x_train"])
                w_test = model.get_factor_weights(arrays_window["x_test"])
                score_train = np.sum(w_train * x_train_last, axis=1)
                score_test = np.sum(w_test * x_test_last, axis=1)

                head = LinearRegression(n_jobs=-1)
                head.fit(score_train.reshape(-1, 1), arrays_window["y_train"])
                y_pred = head.predict(score_test.reshape(-1, 1))

                y_true = arrays_window["y_test"]
                time_index = t_test

                metrics = _evaluate_predictions(y_true, y_pred, time_index)
                metrics["fit_time_seconds"] = fit_time_seconds
                results["models"][model_name] = {
                    "metrics": metrics,
                    "fit_time_seconds": fit_time_seconds,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "time_index": time_index,
                    "sample_info": arrays_window["info_test"],
                    "attention_outputs": model.get_attention_outputs(),
                    "feature_importance": w_train.mean(axis=0),
                    "train_history": model.train_history,
                    "linear_head": {
                        "coef": float(head.coef_.reshape(-1)[0]),
                        "intercept": float(head.intercept_),
                    },
                }
                continue

            fit_kwargs = {}
            if model_name in ("ic_weight", "icir_weight"):
                fit_kwargs["time_index"] = t_train

            fit_started = perf_counter()
            model.fit(
                x_train=x_train_last,
                y_train=arrays_window["y_train"],
                x_valid=x_valid_last,
                y_valid=arrays_window["y_valid"],
                **fit_kwargs,
            )
            fit_time_seconds = perf_counter() - fit_started

            if model_name == "deepfm":
                weights = model.get_factor_weights(x_train_last)
            elif model_name == "lasso":
                weights = getattr(model.model, "coef_", None)
            else:
                weights = getattr(model, "weights", None)

            if weights is None:
                raise RuntimeError(f"{model_name} does not expose factor weights in linear-head mode.")

            weights = np.asarray(weights, dtype=float).reshape(-1)
            score_train = x_train_last @ weights
            score_test = x_test_last @ weights

            head = LinearRegression(n_jobs=-1)
            head.fit(score_train.reshape(-1, 1), arrays_window["y_train"])
            y_pred = head.predict(score_test.reshape(-1, 1))

            y_true = arrays_window["y_test"]
            time_index = t_test

            metrics = _evaluate_predictions(y_true, y_pred, time_index)
            metrics["fit_time_seconds"] = fit_time_seconds
            results["models"][model_name] = {
                "metrics": metrics,
                "fit_time_seconds": fit_time_seconds,
                "y_true": y_true,
                "y_pred": y_pred,
                "time_index": time_index,
                "feature_importance": weights,
                "linear_head": {
                    "coef": float(head.coef_.reshape(-1)[0]),
                    "intercept": float(head.intercept_),
                },
            }
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        if model_name == "mfdan_no_lstm":
            fit_started = perf_counter()
            model.fit(
                x_train=arrays_window["x_train"],
                y_train=arrays_window["y_train"],
                x_valid=arrays_window["x_valid"],
                y_valid=arrays_window["y_valid"],
            )
            fit_time_seconds = perf_counter() - fit_started

            y_pred = model.predict(arrays_window["x_test"], return_attention=True)
            y_true = arrays_window["y_test"]
            time_index = t_test

            metrics = _evaluate_predictions(y_true, y_pred, time_index)
            metrics["fit_time_seconds"] = fit_time_seconds
            results["models"][model_name] = {
                "metrics": metrics,
                "fit_time_seconds": fit_time_seconds,
                "y_true": y_true,
                "y_pred": y_pred,
                "time_index": time_index,
                "sample_info": arrays_window["info_test"],
                "attention_outputs": model.get_attention_outputs(),
                "feature_importance": model.get_feature_importance(),
                "train_history": model.train_history,
            }
            continue

        arrays = build_train_valid_test_arrays(
            X=X,
            y=y,
            splits=splits,
            lookback=data_config.lookback,
            model_type="single_period",
        )

        fit_kwargs = {}
        if model_name in ("ic_weight", "icir_weight"):
            fit_kwargs["time_index"] = arrays["time_train"]

        fit_started = perf_counter()
        model.fit(
            x_train=arrays["x_train"],
            y_train=arrays["y_train"],
            x_valid=arrays["x_valid"],
            y_valid=arrays["y_valid"],
            **fit_kwargs,
        )
        fit_time_seconds = perf_counter() - fit_started

        y_pred = model.predict(arrays["x_test"])
        y_true = arrays["y_test"]
        time_index = arrays["time_test"]

        metrics = _evaluate_predictions(y_true, y_pred, time_index)
        metrics["fit_time_seconds"] = fit_time_seconds
        results["models"][model_name] = {
            "metrics": metrics,
            "fit_time_seconds": fit_time_seconds,
            "y_true": y_true,
            "y_pred": y_pred,
            "time_index": time_index,
            "feature_importance": model.get_feature_importance(),
        }
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results
