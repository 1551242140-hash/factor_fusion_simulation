from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPAttentionScore(nn.Module):
    """
    通用 attention 打分层。
    输入最后一维为 feature_dim，输出最后一维为 1。
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        activation: str = "tanh",
    ):
        super().__init__()

        if activation == "relu":
            act = nn.ReLU()
        elif activation == "gelu":
            act = nn.GELU()
        else:
            act = nn.Tanh()

        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            act,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [..., feature_dim]
        return: [..., 1]
        """
        return self.net(x)


def apply_attention(
    scores: torch.Tensor,
    dim: int,
    attention_type: str = "softmax",
    temperature: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    将 score 转成 attention weights。
    """
    scores = scores / max(temperature, eps)

    if attention_type == "softmax":
        weights = F.softmax(scores, dim=dim)
    elif attention_type == "sigmoid":
        weights = torch.sigmoid(scores)
        weights = weights / (weights.sum(dim=dim, keepdim=True) + eps)
    else:
        raise ValueError(f"Unsupported attention_type: {attention_type}")

    return weights