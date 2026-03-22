from typing import Dict

from config.data_config import DataConfig
from .market_scenarios import get_market_scenario_params
from .factor_scenarios import get_factor_scenario_params


class ScenarioManager:
    """
    统一管理市场场景和因子场景参数。
    """

    def __init__(self, data_config: DataConfig):
        self.data_config = data_config

    def get_scenario_bundle(
        self,
        market_scenario: str = None,
        factor_scenario: str = None,
    ) -> Dict:
        market_scenario = market_scenario or self.data_config.market_scenario
        factor_scenario = factor_scenario or self.data_config.factor_scenario

        market_params = get_market_scenario_params(
            scenario_name=market_scenario,
            bull_mean_shift=self.data_config.bull_mean_shift,
            bear_mean_shift=self.data_config.bear_mean_shift,
            high_vol_multiplier=self.data_config.high_vol_multiplier,
        )

        factor_params = get_factor_scenario_params(
            scenario_name=factor_scenario
        )

        return {
            "market_scenario": market_scenario,
            "factor_scenario": factor_scenario,
            "market_params": market_params,
            "factor_params": factor_params,
        }