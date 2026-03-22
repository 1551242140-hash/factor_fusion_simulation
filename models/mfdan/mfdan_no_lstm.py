from __future__ import annotations

import warnings
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.base_model import BaseModel
from .factor_attention import FactorAttention
from .time_attention import TimeAttention
from .fusion_block import FusionHead


class MFDANNoLSTMNet(nn.Module):
    """
    不含 LSTM 的 MFDAN：
    1. factor attention
    2. time attention
    3. dual attention fusion
    4. pooling
    5. MLP head
    """

    def __init__(self, config, lookback: int, n_factors: int):
        super().__init__()
        self.config = config
        self.lookback = lookback
        self.n_factors = n_factors

        self.factor_attention = FactorAttention(
            hidden_dim=config.factor_attention_hidden_dim,
            attention_type=config.factor_attention_type,
            temperature=config.attention_temperature,
            dropout=config.dropout,
            activation=config.activation,
        )

        self.time_attention = TimeAttention(
            hidden_dim=config.time_attention_hidden_dim,
            attention_type=config.time_attention_type,
            temperature=config.attention_temperature,
            dropout=config.dropout,
            activation=config.activation,
        )

        # pooling 后默认输出 K 维
        self.head = FusionHead(
            input_dim=n_factors,
            hidden_dims=config.fusion_hidden_dims,
            dropout=config.dropout,
            activation=config.activation,
            use_layer_norm=config.use_layer_norm,
            output_dim=config.output_dim,
        )

    def _pool_over_time(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, K]
        return: [B, K]
        """
        if self.config.temporal_pooling == "weighted_sum":
            return x.sum(dim=1)
        if self.config.temporal_pooling == "mean":
            return x.mean(dim=1)
        if self.config.temporal_pooling == "last":
            return x[:, -1, :]
        raise ValueError(f"Unsupported temporal_pooling: {self.config.temporal_pooling}")

    def _pool_over_factor(self, x: torch.Tensor) -> torch.Tensor:
        """
        保留接口；不把 K 压成 1，而是保留 K 维送给 head。
        """
        factor_pooling = getattr(self.config, "factor_pooling", "none")
        if factor_pooling not in ("none", "identity"):
            warnings.warn(
                f"Ignoring factor_pooling={factor_pooling} in MFDANNoLSTM; keep K dimension.",
                RuntimeWarning,
                stacklevel=2,
            )
        return x

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x: [B, L, K]
        """
        x_factor, factor_weights = self.factor_attention(x)   # [B,L,K], [B,L,K]
        x_dual, time_weights = self.time_attention(x_factor)  # [B,L,K], [B,L,K]

        fused = self._pool_over_factor(x_dual)                # [B,L,K]
        pooled = self._pool_over_time(fused)                  # [B,K]

        pred = self.head(pooled)                              # [B,1]

        return {
            "pred": pred,
            "factor_weights": factor_weights,
            "time_weights": time_weights,
            "dual_fused": x_dual,
            "pooled": pooled,
        }


class MFDANNoLSTMModel(BaseModel):
    """
    用于比较因子融合机制的 MFDAN（无 LSTM）。
    输入:
        x: [samples, lookback, n_factors]
    输出:
        y_hat: [samples]
    """

    def __init__(self, config):
        super().__init__(model_name="mfdan_no_lstm", config=config)
        self.net: Optional[MFDANNoLSTMNet] = None
        if hasattr(config, "device"):
            if config.device == "cuda" and not torch.cuda.is_available():
                self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            else:
                self.device = torch.device(config.device)
        else:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

        self.lookback: Optional[int] = None
        self.n_factors: Optional[int] = None

        self.train_history = []
        self.latest_attention_outputs: Dict[str, np.ndarray] = {}

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: Optional[np.ndarray] = None,
        y_valid: Optional[np.ndarray] = None,
        **kwargs,
    ) -> "MFDANNoLSTMModel":
        self.check_input_3d(x_train, y_train)
        y_train = self.ensure_1d(y_train)
        x_train = self.nan_to_num(np.asarray(x_train, dtype=np.float32))
        y_train = np.asarray(y_train, dtype=np.float32)

        if x_valid is not None:
            self.check_input_3d(x_valid, y_valid)
            x_valid = self.nan_to_num(np.asarray(x_valid, dtype=np.float32))
            y_valid = np.asarray(self.ensure_1d(y_valid), dtype=np.float32)

        self.lookback = x_train.shape[1]
        self.n_factors = x_train.shape[2]

        self.net = MFDANNoLSTMNet(
            config=self.config,
            lookback=self.lookback,
            n_factors=self.n_factors,
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.net.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loss_fn = nn.MSELoss()

        train_ds = TensorDataset(
            torch.tensor(x_train, dtype=torch.float32, device=self.device),
            torch.tensor(y_train, dtype=torch.float32, device=self.device).view(-1, 1),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
        )

        best_valid_loss = np.inf
        best_state_dict = None

        if x_valid is not None:
            x_valid_t = torch.tensor(x_valid, dtype=torch.float32, device=self.device)
            y_valid_t = torch.tensor(y_valid, dtype=torch.float32, device=self.device).view(-1, 1)

        for epoch in range(self.config.epochs):
            self.net.train()
            batch_losses = []

            for xb, yb in train_loader:
                out = self.net(xb)
                pred = out["pred"]
                loss = loss_fn(pred, yb)

                optimizer.zero_grad()
                loss.backward()

                if self.config.clip_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.net.parameters(),
                        max_norm=self.config.clip_grad_norm,
                    )

                optimizer.step()
                batch_losses.append(loss.item())

            train_loss = float(np.mean(batch_losses))

            valid_loss = None
            if x_valid is not None:
                self.net.eval()
                valid_losses = []
                with torch.no_grad():
                    for start in range(0, x_valid.shape[0], self.config.batch_size):
                        xv = x_valid_t[start:start + self.config.batch_size]
                        yv = y_valid_t[start:start + self.config.batch_size]
                        out_val = self.net(xv)
                        valid_losses.append(float(loss_fn(out_val["pred"], yv).item()))
                valid_loss = float(np.mean(valid_losses))

                if valid_loss < best_valid_loss:
                    best_valid_loss = valid_loss
                    best_state_dict = {
                        k: v.detach().cpu().clone()
                        for k, v in self.net.state_dict().items()
                    }

            self.train_history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                }
            )

        if best_state_dict is not None:
            self.net.load_state_dict(best_state_dict)

        self.is_fitted = True
        return self

    def predict(
        self,
        x: np.ndarray,
        return_attention: bool = False,
        **kwargs,
    ) -> np.ndarray:
        self.check_input_3d(x)
        if not self.is_fitted or self.net is None:
            raise RuntimeError("Model not fitted.")

        x = self.nan_to_num(np.asarray(x, dtype=np.float32))

        self.net.eval()
        pred_list = []
        fw_list = []
        tw_list = []
        df_list = []
        pooled_list = []
        
        x_t = torch.tensor(x, dtype=torch.float32, device=self.device)
        
        with torch.no_grad():
            for start in range(0, x.shape[0], self.config.batch_size):
                xt = x_t[start:start + self.config.batch_size]
                out = self.net(xt)
                pred_list.append(out["pred"].detach().cpu().numpy().reshape(-1))
                if return_attention:
                    fw_list.append(out["factor_weights"].detach().cpu().numpy())
                    tw_list.append(out["time_weights"].detach().cpu().numpy())
                    df_list.append(out["dual_fused"].detach().cpu().numpy())
                    pooled_list.append(out["pooled"].detach().cpu().numpy())

            pred = np.concatenate(pred_list, axis=0)
            if return_attention:
                self.latest_attention_outputs = {
                    "factor_weights": np.concatenate(fw_list, axis=0),
                    "time_weights": np.concatenate(tw_list, axis=0),
                    "dual_fused": np.concatenate(df_list, axis=0),
                    "pooled": np.concatenate(pooled_list, axis=0),
                }
            return pred

    def get_attention_outputs(self) -> Dict[str, np.ndarray]:
        return self.latest_attention_outputs

    def get_factor_weights(self, x: np.ndarray) -> np.ndarray:
        self.check_input_3d(x)
        if not self.is_fitted or self.net is None:
            raise RuntimeError("Model not fitted.")

        x = self.nan_to_num(np.asarray(x, dtype=np.float32))
        self.net.eval()
        factor_weights_list = []
        
        x_t = torch.tensor(x, dtype=torch.float32, device=self.device)
        
        with torch.no_grad():
            for start in range(0, x.shape[0], self.config.batch_size):
                xt = x_t[start:start + self.config.batch_size]
                out = self.net(xt)
                factor_weights_list.append(out["factor_weights"].detach().cpu().numpy())
            factor_weights = np.concatenate(factor_weights_list, axis=0)

        if factor_weights.ndim != 3:
            raise RuntimeError(f"Unexpected factor_weights shape: {factor_weights.shape}")
        return factor_weights.mean(axis=1)

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        返回平均因子 attention，作为一个粗略的 feature importance。
        shape = [K]
        """
        if not self.latest_attention_outputs:
            return None

        factor_weights = self.latest_attention_outputs.get("factor_weights")
        if factor_weights is None:
            return None

        # [B,L,K] -> [K]
        return factor_weights.mean(axis=(0, 1))
