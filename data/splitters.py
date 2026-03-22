from typing import Dict, Tuple

import numpy as np


def time_based_split(
    n_periods: int,
    train_ratio: float,
    valid_ratio: float,
    test_ratio: float,
) -> Dict[str, np.ndarray]:
    """
    基于时间切分索引。
    """
    total = train_ratio + valid_ratio + test_ratio
    if abs(total - 1.0) > 1e-8:
        raise ValueError("train_ratio + valid_ratio + test_ratio must equal 1.0")

    train_end = int(n_periods * train_ratio)
    valid_end = train_end + int(n_periods * valid_ratio)

    train_idx = np.arange(0, train_end)
    valid_idx = np.arange(train_end, valid_end)
    test_idx = np.arange(valid_end, n_periods)

    return {
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
    }