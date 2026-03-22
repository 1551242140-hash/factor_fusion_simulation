from typing import Dict, Optional

import numpy as np
import pandas as pd

from config.data_config import DataConfig
from .latent_process import build_market_latent_series, build_time_varying_betas
from .factor_builder import build_factor_panel
from .return_builder import build_return_panel
from .scenario_manager import ScenarioManager
from .splitters import time_based_split


class SyntheticDataGenerator:
    """
    生成模拟股票-时间-因子面板数据。
    """

    def __init__(
        self,
        config: DataConfig,
        seed: int = 42,
    ):
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.scenario_manager = ScenarioManager(config)

    def generate(
        self,
        market_scenario: Optional[str] = None,
        factor_scenario: Optional[str] = None,
    ) -> Dict:
        bundle = self.scenario_manager.get_scenario_bundle(
            market_scenario=market_scenario,
            factor_scenario=factor_scenario,
        )

        market_params = bundle["market_params"]
        factor_params = bundle["factor_params"]

        latent_dict = build_market_latent_series(
            config=self.config,
            market_params=market_params,
            rng=self.rng,
        )

        true_betas = build_time_varying_betas(
            config=self.config,
            factor_params=factor_params,
            rng=self.rng,
        )

        X = build_factor_panel(
            config=self.config,
            factor_params=factor_params,
            latent_dict=latent_dict,
            rng=self.rng,
        )

        y = build_return_panel(
            X=X,
            config=self.config,
            factor_params=factor_params,
            latent_dict=latent_dict,
            true_betas=true_betas,
            rng=self.rng,
        )

        data_dict = self._build_output_dict(
            X=X,
            y=y,
            latent_dict=latent_dict,
            true_betas=true_betas,
            bundle=bundle,
        )
        return data_dict

    def _build_output_dict(
        self,
        X: np.ndarray,
        y: np.ndarray,
        latent_dict: Dict,
        true_betas: np.ndarray,
        bundle: Dict,
    ) -> Dict:
        split_dict = time_based_split(
            n_periods=self.config.n_periods,
            train_ratio=self.config.train_ratio,
            valid_ratio=self.config.valid_ratio,
            test_ratio=self.config.test_ratio,
        )

        panel_df = self._to_panel_dataframe(X=X, y=y)

        return {
            "X": X,  # [T, N, K]
            "y": y,  # [T, N]
            "panel_df": panel_df,
            "true_betas": true_betas,  # [T, K]
            "market_return": latent_dict["market_return"],
            "market_vol": latent_dict["market_vol"],
            "regimes": latent_dict["regimes"],
            "splits": split_dict,
            "scenario_bundle": bundle,
            "meta": {
                "n_periods": self.config.n_periods,
                "n_assets": self.config.n_assets,
                "n_factors": self.config.n_factors,
                "lookback": self.config.lookback,
                "prediction_horizon": self.config.prediction_horizon,
                "seed": self.seed,
            },
        }

    def _to_panel_dataframe(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> pd.DataFrame:
        T, N, K = X.shape

        records = []
        factor_cols = [f"factor_{k}" for k in range(K)]

        for t in range(T):
            for i in range(N):
                row = {
                    self.config.time_col: t,
                    self.config.asset_col: i,
                    self.config.target_col: y[t, i],
                }
                for k in range(K):
                    row[factor_cols[k]] = X[t, i, k]
                records.append(row)

        return pd.DataFrame(records)