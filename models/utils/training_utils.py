from typing import Generator, Tuple

import numpy as np
import torch


def set_torch_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x


def to_tensor(x, dtype=torch.float32):
    if isinstance(x, np.ndarray):
        return torch.tensor(x, dtype=dtype)
    return x


def mini_batch(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """
    简单 numpy mini-batch
    """
    n = x.shape[0]
    idx = np.arange(n)

    if shuffle:
        np.random.shuffle(idx)

    for i in range(0, n, batch_size):
        batch_idx = idx[i:i + batch_size]
        yield x[batch_idx], y[batch_idx]