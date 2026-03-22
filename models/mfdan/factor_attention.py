from typing import Dict, Tuple

import torch
import torch.nn as nn

from .attention_layers import MLPAttentionScore, apply_attention


class FactorAttention(nn.Module):
    """
    因子维 attention。
    输入:
        x: [B, L, K]
    输出:
        weighted_x: [B, L, K]
        factor_weights: [B, L, K]
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        attention_type: str = "softmax",
        temperature: float = 1.0,
        dropout: float = 0.0,
        activation: str = "tanh",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attention_type = attention_type
        self.temperature = temperature
        self.dropout = dropout
        self.activation = activation

        self.scorer = MLPAttentionScore(
            feature_dim=1,
            hidden_dim=hidden_dim,
            dropout=dropout,
            activation=activation,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B, L, K]
        """
        if x.ndim != 3:
            raise ValueError(f"x must be [B, L, K], got {tuple(x.shape)}")

        b, l, k = x.shape

        x_expanded = x.unsqueeze(-1)                      # [B, L, K, 1]
        scores = self.scorer(x_expanded).squeeze(-1)     # [B, L, K]

        factor_weights = apply_attention(
            scores=scores,
            dim=2,
            attention_type=self.attention_type,
            temperature=self.temperature,
        )                                                # [B, L, K]

        weighted_x = x * factor_weights                  # [B, L, K]
        return weighted_x, factor_weights