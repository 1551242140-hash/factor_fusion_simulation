import numpy as np
import pandas as pd

from models.base_model import BaseModel
from .ic_weight import compute_ic


class ICIRWeightModel(BaseModel):
    """
    ICIR加权：
    w_k = mean(IC_k) / std(IC_k)
    """

    def __init__(self, config=None):
        super().__init__(model_name="icir_weight", config=config)
        self.weights = None

    def fit(self, x_train, y_train, time_index=None, **kwargs):
        self.check_input_2d(x_train, y_train)

        if time_index is None:
            raise ValueError("ICIRWeightModel requires time_index.")

        df = pd.DataFrame(x_train)
        df["y"] = y_train
        df["t"] = time_index

        ic_list = []
        for t, group in df.groupby("t"):
            x = group.drop(columns=["y", "t"]).values
            y = group["y"].values
            ic = compute_ic(x, y)
            ic_list.append(ic)

        ic_mat = np.vstack(ic_list)

        mean_ic = np.nanmean(ic_mat, axis=0)
        std_ic = np.nanstd(ic_mat, axis=0)

        icir = mean_ic / (std_ic + 1e-8)

        if self.config and self.config.use_abs_ic:
            icir = np.abs(icir)

        if self.config and self.config.normalize_weights:
            denom = np.sum(np.abs(icir)) + 1e-12
            self.weights = icir / denom
        else:
            self.weights = icir

        self.is_fitted = True
        return self

    def predict(self, x, **kwargs):
        self.check_input_2d(x)
        return x @ self.weights