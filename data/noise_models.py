from typing import Optional

import numpy as np


def generate_noise(
    size,
    noise_type: str = "gaussian",
    std: float = 1.0,
    student_t_df: int = 5,
    jump_prob: float = 0.03,
    jump_scale: float = 3.0,
    rng: Optional[np.random.Generator] = None,
):
    """
    生成不同类型噪声。
    """
    if rng is None:
        rng = np.random.default_rng()

    if noise_type == "gaussian":
        return rng.normal(loc=0.0, scale=std, size=size)

    if noise_type == "student_t":
        return rng.standard_t(df=student_t_df, size=size) * std

    if noise_type == "heteroskedastic":
        base = rng.normal(loc=0.0, scale=1.0, size=size)
        scale = np.abs(rng.normal(loc=1.0, scale=0.5, size=size))
        return base * scale * std

    if noise_type == "jump":
        base = rng.normal(loc=0.0, scale=std, size=size)
        jumps = rng.uniform(size=size) < jump_prob
        jump_values = rng.normal(loc=0.0, scale=jump_scale * std, size=size)
        return base + jumps * jump_values

    raise ValueError(f"Unsupported noise_type: {noise_type}")