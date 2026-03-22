from typing import List

import torch
import torch.nn as nn


class FusionHead(nn.Module):
    """
    attention 融合后的预测头。
    输入:
        z: [B, D]
    输出:
        y_hat: [B, 1]
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        dropout: float = 0.0,
        activation: str = "relu",
        use_layer_norm: bool = False,
        output_dim: int = 1,
    ):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            if use_layer_norm:
                layers.append(nn.LayerNorm(h))

            if activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            else:
                layers.append(nn.ReLU())

            layers.append(nn.Dropout(dropout))
            prev_dim = h

        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)