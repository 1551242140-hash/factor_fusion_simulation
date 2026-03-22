from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class MarketScenarioSpec:
    name: str
    mean_shift: float
    vol_multiplier: float
    regime_type: str


def get_market_scenario_params(
    scenario_name: str,
    bull_mean_shift: float,
    bear_mean_shift: float,
    high_vol_multiplier: float,
) -> Dict:
    """
    返回市场场景参数。
    """
    if scenario_name == "baseline":
        return {
            "name": "baseline",
            "mean_shift": 0.0,
            "vol_multiplier": 1.0,
            "regime_type": "stationary",
        }

    if scenario_name == "bull":
        return {
            "name": "bull",
            "mean_shift": bull_mean_shift,
            "vol_multiplier": 0.9,
            "regime_type": "stationary",
        }

    if scenario_name == "bear":
        return {
            "name": "bear",
            "mean_shift": bear_mean_shift,
            "vol_multiplier": 1.2,
            "regime_type": "stationary",
        }

    if scenario_name == "high_vol":
        return {
            "name": "high_vol",
            "mean_shift": 0.0,
            "vol_multiplier": high_vol_multiplier,
            "regime_type": "stationary",
        }

    if scenario_name == "regime_switch":
        return {
            "name": "regime_switch",
            "mean_shift": 0.0,
            "vol_multiplier": 1.0,
            "regime_type": "regime_switch",
        }

    raise ValueError(f"Unsupported market scenario: {scenario_name}")


def simulate_regime_path(
    n_periods: int,
    switch_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    生成市场状态路径：
    0 = neutral
    1 = bull
    2 = bear
    3 = high_vol
    """
    regimes = np.zeros(n_periods, dtype=int)
    current = 0

    for t in range(1, n_periods):
        if rng.uniform() < switch_prob:
            current = int(rng.integers(low=0, high=4))
        regimes[t] = current

    return regimes