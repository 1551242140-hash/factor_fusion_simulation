from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EqualWeightConfig:
    normalize_weights: bool = True
    long_only: bool = False


@dataclass
class ICWeightConfig:
    lookback_window: int = 24
    min_periods: int = 12
    rank_ic: bool = True
    normalize_weights: bool = True
    long_only: bool = False
    use_abs_ic: bool = False


@dataclass
class ICIRWeightConfig:
    lookback_window: int = 24
    min_periods: int = 12
    rank_ic: bool = True
    normalize_weights: bool = True
    long_only: bool = False
    use_abs_ic: bool = False
    eps: float = 1e-8


@dataclass
class LassoConfig:
    alpha: float = 0.001
    fit_intercept: bool = True
    max_iter: int = 5000
    standardize_x: bool = True
    positive: bool = False


@dataclass
class DeepFMConfig:
    use_torch: bool = True
    device: str = "cuda"
    embedding_dim: int = 8
    hidden_dims: List[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.1
    learning_rate: float = 1e-3
    batch_size: int = 512
    epochs: int = 5  # 从 20 减小到 5
    weight_decay: float = 1e-5
    activation: str = "relu"
    output_dim: int = 1


@dataclass
class MFDANNoLSTMConfig:
    """
    不含 LSTM 的 MFDAN 配置：
    仅比较因子融合机制，不做时序递归建模。
    """
    use_torch: bool = True
    device: str = "cuda"

    # attention 结构
    factor_attention_hidden_dim: int = 32
    time_attention_hidden_dim: int = 32
    fusion_hidden_dims: List[int] = field(default_factory=lambda: [64, 32])

    # 聚合方式
    factor_attention_type: str = "softmax"   # softmax / sigmoid
    time_attention_type: str = "softmax"     # softmax / sigmoid
    temporal_pooling: str = "weighted_sum"   # weighted_sum / mean / last
    factor_pooling: str = "none"             # none / identity

    # 训练参数
    dropout: float = 0.1
    learning_rate: float = 1e-3
    batch_size: int = 512
    epochs: int = 10  # 从 30 减小到 10
    weight_decay: float = 1e-5
    activation: str = "relu"

    # 输出层
    output_dim: int = 1

    # 正则与稳定性
    attention_temperature: float = 1.0
    clip_grad_norm: Optional[float] = 1.0
    use_layer_norm: bool = False


@dataclass
class ModelConfig:
    equal_weight: EqualWeightConfig = field(default_factory=EqualWeightConfig)
    ic_weight: ICWeightConfig = field(default_factory=ICWeightConfig)
    icir_weight: ICIRWeightConfig = field(default_factory=ICIRWeightConfig)
    lasso: LassoConfig = field(default_factory=LassoConfig)
    deepfm: DeepFMConfig = field(default_factory=DeepFMConfig)
    mfdan_no_lstm: MFDANNoLSTMConfig = field(default_factory=MFDANNoLSTMConfig)
