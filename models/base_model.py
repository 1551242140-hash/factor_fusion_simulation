from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np


class BaseModel(ABC):
    """
    所有模型的统一基类。

    约定：
    1. fit 接收 numpy 数组
    2. predict 返回一维 numpy 数组，shape = [n_samples]
    3. evaluate 默认返回若干基础误差指标
    4. 子类可以重写 evaluate / get_feature_importance / save / load
    """

    def __init__(
        self,
        model_name: str,
        config: Optional[Any] = None,
    ):
        self.model_name = model_name
        self.config = config
        self.is_fitted = False

    @abstractmethod
    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: Optional[np.ndarray] = None,
        y_valid: Optional[np.ndarray] = None,
        **kwargs,
    ) -> "BaseModel":
        """
        训练模型。
        """
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        x: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        """
        预测。
        返回 shape = [n_samples]
        """
        raise NotImplementedError

    def fit_predict(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        x_valid: Optional[np.ndarray] = None,
        y_valid: Optional[np.ndarray] = None,
        **kwargs,
    ) -> np.ndarray:
        """
        先训练再预测。
        """
        self.fit(
            x_train=x_train,
            y_train=y_train,
            x_valid=x_valid,
            y_valid=y_valid,
            **kwargs,
        )
        return self.predict(x_test, **kwargs)

    def evaluate(
        self,
        x: np.ndarray,
        y_true: np.ndarray,
        **kwargs,
    ) -> Dict[str, float]:
        """
        默认评估指标。
        """
        y_pred = self.predict(x, **kwargs)
        return self.compute_regression_metrics(y_true=y_true, y_pred=y_pred)

    @staticmethod
    def compute_regression_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, float]:
        """
        计算基础回归指标。
        """
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Shape mismatch: y_true.shape={y_true.shape}, y_pred.shape={y_pred.shape}"
            )

        err = y_pred - y_true
        mse = float(np.mean(err ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(err)))

        var_y = float(np.var(y_true))
        r2 = float(1.0 - mse / (var_y + 1e-12))

        return {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
        }

    @staticmethod
    def check_input_2d(
        x: np.ndarray,
        y: Optional[np.ndarray] = None,
        y_name: str = "y",
    ) -> None:
        """
        检查二维输入，适合单期/扁平化特征模型。
        """
        if not isinstance(x, np.ndarray):
            raise TypeError("x must be a numpy.ndarray")
        if x.ndim != 2:
            raise ValueError(f"x must be 2D, got shape={x.shape}")

        if y is not None:
            if not isinstance(y, np.ndarray):
                raise TypeError(f"{y_name} must be a numpy.ndarray")
            if y.ndim not in (1, 2):
                raise ValueError(f"{y_name} must be 1D or 2D, got shape={y.shape}")
            if x.shape[0] != y.reshape(-1).shape[0]:
                raise ValueError(
                    f"x and {y_name} sample size mismatch: {x.shape[0]} vs {y.reshape(-1).shape[0]}"
                )

    @staticmethod
    def check_input_3d(
        x: np.ndarray,
        y: Optional[np.ndarray] = None,
        y_name: str = "y",
    ) -> None:
        """
        检查三维输入，适合窗口类模型。
        """
        if not isinstance(x, np.ndarray):
            raise TypeError("x must be a numpy.ndarray")
        if x.ndim != 3:
            raise ValueError(f"x must be 3D, got shape={x.shape}")

        if y is not None:
            if not isinstance(y, np.ndarray):
                raise TypeError(f"{y_name} must be a numpy.ndarray")
            if y.ndim not in (1, 2):
                raise ValueError(f"{y_name} must be 1D or 2D, got shape={y.shape}")
            if x.shape[0] != y.reshape(-1).shape[0]:
                raise ValueError(
                    f"x and {y_name} sample size mismatch: {x.shape[0]} vs {y.reshape(-1).shape[0]}"
                )

    @staticmethod
    def ensure_1d(y: np.ndarray) -> np.ndarray:
        """
        将标签压成 1D。
        """
        return np.asarray(y, dtype=float).reshape(-1)

    @staticmethod
    def nan_to_num(
        x: np.ndarray,
        nan: float = 0.0,
        posinf: float = 0.0,
        neginf: float = 0.0,
    ) -> np.ndarray:
        """
        替换无效值。
        """
        return np.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)

    def get_params(self) -> Dict[str, Any]:
        """
        返回当前模型配置参数。
        """
        if self.config is None:
            return {}
        if hasattr(self.config, "__dict__"):
            return dict(self.config.__dict__)
        return {"config": self.config}

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        子类可选实现。
        """
        return None

    def summary(self) -> Dict[str, Any]:
        """
        返回模型摘要信息。
        """
        return {
            "model_name": self.model_name,
            "is_fitted": self.is_fitted,
            "params": self.get_params(),
        }

    def save(self, path: str) -> None:
        """
        可选：由子类重写。
        """
        raise NotImplementedError(f"{self.model_name} does not implement save().")

    def load(self, path: str) -> "BaseModel":
        """
        可选：由子类重写。
        """
        raise NotImplementedError(f"{self.model_name} does not implement load().")