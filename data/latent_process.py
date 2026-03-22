from typing import Dict, Optional, Tuple

import numpy as np

from config.data_config import DataConfig
from .market_scenarios import simulate_regime_path
from .noise_models import generate_noise


def build_market_latent_series(
    config: DataConfig,
    market_params: Dict,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """
    生成市场层 latent process。
    包括：
    - market_return
    - market_vol
    - regimes
    """
    if rng is None:
        rng = np.random.default_rng()

    T = config.n_periods

    if market_params["regime_type"] == "regime_switch":
        regimes = simulate_regime_path(
            n_periods=T,
            switch_prob=config.regime_switch_prob,
            rng=rng,
        )
    else:
        regimes = np.zeros(T, dtype=int)

    market_return = np.zeros(T, dtype=float)
    market_vol = np.ones(T, dtype=float) * config.market_noise_std * market_params["vol_multiplier"]

    for t in range(T):
        regime = regimes[t]

        mean_shift = market_params["mean_shift"]
        vol_multiplier = market_params["vol_multiplier"]

        if market_params["regime_type"] == "regime_switch":
            if regime == 1:  # bull
                mean_shift = config.bull_mean_shift
                vol_multiplier = 0.9
            elif regime == 2:  # bear
                mean_shift = config.bear_mean_shift
                vol_multiplier = 1.2
            elif regime == 3:  # high vol
                mean_shift = 0.0
                vol_multiplier = config.high_vol_multiplier
            else:
                mean_shift = 0.0
                vol_multiplier = 1.0

        vol_t = config.market_noise_std * vol_multiplier
        market_vol[t] = vol_t

        shock = generate_noise(
            size=1,
            noise_type=config.noise_type,
            std=vol_t,
            student_t_df=config.student_t_df,
            jump_prob=config.jump_prob,
            jump_scale=config.jump_scale,
            rng=rng,
        )[0]

        if t == 0:
            market_return[t] = mean_shift + shock
        else:
            market_return[t] = 0.2 * market_return[t - 1] + mean_shift + shock

    return {
        "market_return": market_return,
        "market_vol": market_vol,
        "regimes": regimes,
    }


def build_time_varying_betas(
    config: DataConfig,
    factor_params: Dict,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    构造时变真实因子收益系数:
    shape = [T, K]
    """
    if rng is None:
        rng = np.random.default_rng()

    T = config.n_periods
    K = config.n_factors

    betas = np.zeros((T, K), dtype=float)

    base = np.zeros(K, dtype=float)
    base[: config.n_true_factors] = config.factor_signal_strength

    if config.n_nonlinear_factors > 0:
        start = config.n_true_factors + config.n_noise_factors + config.n_redundant_factors
        end = start + config.n_nonlinear_factors
        base[start:end] = config.nonlinear_signal_strength

    if factor_params.get("sparse_mode", False):
        active_idx = np.arange(config.n_true_factors)
        keep_n = max(1, len(active_idx) // 2)
        keep_idx = rng.choice(active_idx, size=keep_n, replace=False)
        sparse_base = np.zeros_like(base)
        sparse_base[keep_idx] = base[keep_idx]
        if config.n_nonlinear_factors > 0:
            start = config.n_true_factors + config.n_noise_factors + config.n_redundant_factors
            end = start + config.n_nonlinear_factors
            sparse_base[start:end] = base[start:end]
        base = sparse_base

    betas[0] = base.copy()

    use_time_varying = factor_params.get("time_varying_beta", config.time_varying_beta)
    signal_flip_prob = factor_params.get("signal_flip_prob", 0.0)

    for t in range(1, T):
        if use_time_varying:
            drift = rng.normal(loc=0.0, scale=config.beta_drift_std, size=K)
            betas[t] = config.factor_decay * betas[t - 1] + drift
        else:
            betas[t] = betas[t - 1]

        if signal_flip_prob > 0:
            flips = rng.uniform(size=K) < signal_flip_prob
            betas[t, flips] *= -1.0

    return betas