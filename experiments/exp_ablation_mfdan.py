from copy import deepcopy
from time import perf_counter
from typing import Dict, List, Optional

import numpy as np
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ModuleNotFoundError:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None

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
from evaluation import ResultCollector
from models.base_model import BaseModel
try:
    from models.mfdan.mfdan_no_lstm import MFDANNoLSTMModel
except ModuleNotFoundError:
    MFDANNoLSTMModel = None


if torch is not None:
    class MeanPoolingMLPNet(nn.Module):
        def __init__(self, lookback: int, n_factors: int, hidden_dims, dropout: float = 0.1):
            super().__init__()
            layers = []
            input_dim = n_factors
            prev = input_dim
            for h in hidden_dims:
                layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            layers += [nn.Linear(prev, 1)]
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            pooled = x.mean(dim=1)
            pred = self.net(pooled)
            return {"pred": pred, "pooled": pooled}


    class MeanPoolingMLPModel(BaseModel):
        def __init__(self, config):
            super().__init__(model_name="mean_pooling_mlp", config=config)
            self.net = None
            if hasattr(config, "device"):
                if config.device == "cuda" and not torch.cuda.is_available():
                    self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                else:
                    self.device = torch.device(config.device)
            else:
                if torch.cuda.is_available():
                    self.device = torch.device("cuda")
                elif torch.backends.mps.is_available():
                    self.device = torch.device("mps")
                else:
                    self.device = torch.device("cpu")
                    
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

        def fit(self, x_train, y_train, x_valid=None, y_valid=None, **kwargs):
            self.check_input_3d(x_train, y_train)
            x_train = np.asarray(x_train, dtype=np.float32)
            y_train = self.ensure_1d(y_train).astype(np.float32)

            self.net = MeanPoolingMLPNet(
                lookback=x_train.shape[1],
                n_factors=x_train.shape[2],
                hidden_dims=self.config.fusion_hidden_dims,
                dropout=self.config.dropout,
            ).to(self.device)

            optimizer = torch.optim.Adam(
                self.net.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
            loss_fn = nn.MSELoss()
            
            x_train_t = torch.tensor(x_train, dtype=torch.float32, device=self.device)
            y_train_t = torch.tensor(y_train, dtype=torch.float32, device=self.device).view(-1, 1)

            ds = TensorDataset(x_train_t, y_train_t)
            dl = DataLoader(ds, batch_size=self.config.batch_size, shuffle=True)

            for _ in range(self.config.epochs):
                self.net.train()
                for xb, yb in dl:
                    out = self.net(xb)
                    loss = loss_fn(out["pred"], yb)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            self.is_fitted = True
            return self

        def predict(self, x, **kwargs):
            self.check_input_3d(x)
            x = np.asarray(x, dtype=np.float32)
            self.net.eval()
            x_t = torch.tensor(x, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                out = self.net(x_t)
                return out["pred"].detach().cpu().numpy().reshape(-1)
else:
    MeanPoolingMLPNet = None
    MeanPoolingMLPModel = None


def _preprocess_panel(X: np.ndarray) -> np.ndarray:
    X = cross_sectional_winsorize_panel(X, lower_q=0.01, upper_q=0.99)
    X = cross_sectional_zscore(X)
    return X


def _eval(y_true, y_pred, time_index):
    out = {}
    out.update(regression_metrics(y_true, y_pred))
    out.update(cross_sectional_metrics_by_time(y_true, y_pred, time_index))
    out.update(ranking_metrics_by_time(y_true, y_pred, time_index, k=10, n_groups=5))
    return out


def run_mfdan_ablation_experiment(
    data_config: DataConfig,
    model_config: ModelConfig,
    market_scenario: str = "baseline",
    factor_scenario: str = "mixed",
    seeds: Optional[List[int]] = None,
) -> Dict:
    """
    MFDAN 消融：
    1. full dual-attention
    2. factor-only
    3. time-only
    4. mean-pooling MLP
    """
    if torch is None or MFDANNoLSTMModel is None or MeanPoolingMLPModel is None:
        raise ModuleNotFoundError("mfdan ablation requires torch. Install torch or disable run_ablation.")
    seeds = seeds or [42, 52, 62]
    collector = ResultCollector()
    detailed_results = []

    for seed in seeds:
        generator = SyntheticDataGenerator(config=data_config, seed=seed)
        data_dict = generator.generate(
            market_scenario=market_scenario,
            factor_scenario=factor_scenario,
        )

        X = _preprocess_panel(data_dict["X"])
        y = data_dict["y"]
        splits = data_dict["splits"]

        arrays = build_train_valid_test_arrays(
            X=X,
            y=y,
            splits=splits,
            lookback=data_config.lookback,
            model_type="window",
        )

        variants = []

        # 1) full
        cfg_full = deepcopy(model_config.mfdan_no_lstm)
        model_full = MFDANNoLSTMModel(cfg_full)
        variants.append(("mfdan_full", model_full))

        # 2) factor-only: 时间维 attention 改成接近均匀
        cfg_factor_only = deepcopy(model_config.mfdan_no_lstm)
        cfg_factor_only.time_attention_type = "sigmoid"
        cfg_factor_only.attention_temperature = 1e6
        model_factor_only = MFDANNoLSTMModel(cfg_factor_only)
        variants.append(("mfdan_factor_only", model_factor_only))

        # 3) time-only: 因子维 attention 改成接近均匀
        cfg_time_only = deepcopy(model_config.mfdan_no_lstm)
        cfg_time_only.factor_attention_type = "sigmoid"
        cfg_time_only.attention_temperature = 1e6
        model_time_only = MFDANNoLSTMModel(cfg_time_only)
        variants.append(("mfdan_time_only", model_time_only))

        # 4) no attention
        cfg_mean = deepcopy(model_config.mfdan_no_lstm)
        model_mean = MeanPoolingMLPModel(cfg_mean)
        variants.append(("mean_pooling_mlp", model_mean))

        seed_result = {
            "seed": seed,
            "variants": {},
        }

        for variant_name, model in variants:
            fit_started = perf_counter()
            model.fit(
                x_train=arrays["x_train"],
                y_train=arrays["y_train"],
                x_valid=arrays["x_valid"],
                y_valid=arrays["y_valid"],
            )
            fit_time_seconds = perf_counter() - fit_started
            y_pred = model.predict(arrays["x_test"])
            y_true = arrays["y_test"]
            time_index = arrays["info_test"][:, 0]

            metrics = _eval(y_true, y_pred, time_index)
            metrics["fit_time_seconds"] = fit_time_seconds
            seed_result["variants"][variant_name] = {
                "metrics": metrics,
                "fit_time_seconds": fit_time_seconds,
                "y_true": y_true,
                "y_pred": y_pred,
                "time_index": time_index,
            }

            collector.add_record(
                model_name=variant_name,
                market_scenario=market_scenario,
                factor_scenario=factor_scenario,
                seed=seed,
                metrics=metrics,
            )

        detailed_results.append(seed_result)

    return {
        "records_df": collector.to_dataframe(),
        "summary_df": collector.summary(by=["model_name"]),
        "detailed_results": detailed_results,
    }
