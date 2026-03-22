from typing import Dict, Optional

import numpy as np

from config.data_config import DataConfig
from .noise_models import generate_noise


def build_return_panel(
    X: np.ndarray,
    config: DataConfig,
    factor_params: Dict,
    latent_dict: Dict[str, np.ndarray],
    true_betas: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    根据因子和真实 beta 生成未来收益。
    输入:
        X: [T, N, K]
        true_betas: [T, K]
    输出:
        y: [T, N]
    """
    if rng is None:
        rng = np.random.default_rng()

    T, N, K = X.shape
    y = np.zeros((T, N), dtype=float)

    market_return = latent_dict["market_return"]
    nonlinear_multiplier = factor_params.get("nonlinear_multiplier", 1.0)

    true_end = config.n_true_factors
    noise_end = true_end + config.n_noise_factors
    red_end = noise_end + config.n_redundant_factors
    nonlin_start = red_end
    nonlin_end = nonlin_start + config.n_nonlinear_factors

    for t in range(T):
        linear_part = X[t] @ true_betas[t]

        nonlinear_part = np.zeros(N, dtype=float)
        if config.n_nonlinear_factors > 0:
            for j in range(nonlin_start, nonlin_end):
                nonlinear_part += np.sin(X[t, :, j]) * config.nonlinear_signal_strength

        interaction_part = np.zeros(N, dtype=float)
        if config.n_true_factors >= 2:
            interaction_part = (
                X[t, :, 0] * X[t, :, 1] * config.interaction_signal_strength
            )

        market_part = market_return[t]

        noise = generate_noise(
            size=N,
            noise_type=config.noise_type,
            std=config.base_return_noise_std,
            student_t_df=config.student_t_df,
            jump_prob=config.jump_prob,
            jump_scale=config.jump_scale,
            rng=rng,
        )

        idio_noise = rng.normal(loc=0.0, scale=config.idiosyncratic_noise_std, size=N)

        y[t] = (
            linear_part
            + nonlinear_multiplier * nonlinear_part
            + interaction_part
            + market_part
            + noise
            + idio_noise
        )

    return y