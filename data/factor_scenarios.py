from typing import Dict


def get_factor_scenario_params(scenario_name: str) -> Dict:
    """
    返回因子结构场景的控制参数。
    """
    if scenario_name == "stable_signal":
        return {
            "time_varying_beta": False,
            "collinear_strength_multiplier": 0.5,
            "nonlinear_multiplier": 0.5,
            "sparse_mode": False,
            "signal_flip_prob": 0.0,
        }

    if scenario_name == "collinear":
        return {
            "time_varying_beta": False,
            "collinear_strength_multiplier": 1.5,
            "nonlinear_multiplier": 0.5,
            "sparse_mode": False,
            "signal_flip_prob": 0.0,
        }

    if scenario_name == "sparse_signal":
        return {
            "time_varying_beta": False,
            "collinear_strength_multiplier": 1.0,
            "nonlinear_multiplier": 0.5,
            "sparse_mode": True,
            "signal_flip_prob": 0.0,
        }

    if scenario_name == "time_varying_signal":
        return {
            "time_varying_beta": True,
            "collinear_strength_multiplier": 1.0,
            "nonlinear_multiplier": 0.8,
            "sparse_mode": False,
            "signal_flip_prob": 0.05,
        }

    if scenario_name == "nonlinear_signal":
        return {
            "time_varying_beta": True,
            "collinear_strength_multiplier": 1.0,
            "nonlinear_multiplier": 1.5,
            "sparse_mode": False,
            "signal_flip_prob": 0.02,
        }

    if scenario_name == "mixed":
        return {
            "time_varying_beta": True,
            "collinear_strength_multiplier": 1.2,
            "nonlinear_multiplier": 1.2,
            "sparse_mode": False,
            "signal_flip_prob": 0.03,
        }

    raise ValueError(f"Unsupported factor scenario: {scenario_name}")