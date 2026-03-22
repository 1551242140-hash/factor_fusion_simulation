from typing import Dict, Optional

import numpy as np

from config.data_config import DataConfig
from .noise_models import generate_noise


def build_factor_panel(
    config: DataConfig,
    factor_params: Dict,
    latent_dict: Dict[str, np.ndarray],
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    生成因子面板数据 X
    shape = [T, N, K]
    """
    if rng is None:
        rng = np.random.default_rng()

    T = config.n_periods
    N = config.n_assets
    K = config.n_factors

    X = np.zeros((T, N, K), dtype=float)

    market_return = latent_dict["market_return"]
    market_vol = latent_dict["market_vol"]

    n_true = config.n_true_factors
    n_noise = config.n_noise_factors
    n_redundant = config.n_redundant_factors
    n_nonlinear = config.n_nonlinear_factors

    collinear_multiplier = factor_params.get("collinear_strength_multiplier", 1.0)

    for t in range(T):
        common_style = rng.normal(loc=0.0, scale=config.factor_std, size=(N, n_true))

        # true factors：带市场相关与截面扰动
        for k in range(n_true):
            exposure = (
                0.5 * common_style[:, k]
                + 0.3 * market_return[t]
                + 0.2 * rng.normal(loc=0.0, scale=config.cross_sectional_std, size=N)
            )
            X[t, :, k] = exposure

        # noise factors
        noise_start = n_true
        noise_end = noise_start + n_noise
        if n_noise > 0:
            X[t, :, noise_start:noise_end] = rng.normal(
                loc=config.factor_mean,
                scale=config.factor_std * max(1.0, market_vol[t] / max(config.market_noise_std, 1e-8)),
                size=(N, n_noise),
            )

        # redundant factors：由 true factors 线性组合得到
        red_start = noise_end
        red_end = red_start + n_redundant
        if n_redundant > 0:
            for j in range(n_redundant):
                source_idx = j % max(n_true, 1)
                X[t, :, red_start + j] = (
                    collinear_multiplier * X[t, :, source_idx]
                    + generate_noise(
                        size=N,
                        noise_type="gaussian",
                        std=config.redundant_factor_noise_std,
                        rng=rng,
                    )
                )

        # nonlinear factors
        nonlin_start = red_end
        nonlin_end = nonlin_start + n_nonlinear
        if n_nonlinear > 0:
            base_a = X[t, :, 0]
            base_b = X[t, :, 1] if n_true > 1 else X[t, :, 0]

            for j in range(n_nonlinear):
                if j % 2 == 0:
                    X[t, :, nonlin_start + j] = np.tanh(base_a) + 0.1 * rng.normal(size=N)
                else:
                    X[t, :, nonlin_start + j] = (base_a * base_b) + 0.1 * rng.normal(size=N)

    return X