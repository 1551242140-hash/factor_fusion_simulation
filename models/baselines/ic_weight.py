import numpy as np
import pandas as pd

from models.base_model import BaseModel


def compute_ic(x, y):
    """
    计算每个因子的截面IC。
    x: [N, K]
    y: [N]
    """
    from scipy.stats import rankdata
    # 向量化计算 Spearman 相关系数
    xr = rankdata(x, axis=0)
    yr = rankdata(y)
    xr = xr - xr.mean(axis=0)
    yr = yr - yr.mean()
    cov = (xr * yr[:, None]).sum(axis=0)
    var_x = (xr**2).sum(axis=0)
    var_y = (yr**2).sum()
    ic = cov / np.sqrt(var_x * var_y + 1e-12)
    return ic


class ICWeightModel(BaseModel):
    """
    IC加权：
    w_k = mean(IC_k)
    """

    def __init__(self, config=None):
        super().__init__(model_name="ic_weight", config=config)
        self.weights = None

    def fit(self, x_train, y_train, time_index=None, **kwargs):
        self.check_input_2d(x_train, y_train)

        if time_index is None:
            raise ValueError("ICWeightModel requires time_index.")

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

        if self.config and self.config.use_abs_ic:
            mean_ic = np.abs(mean_ic)

        if self.config and self.config.normalize_weights:
            denom = np.sum(np.abs(mean_ic)) + 1e-12
            self.weights = mean_ic / denom
        else:
            self.weights = mean_ic

        self.is_fitted = True
        return self

    def predict(self, x, **kwargs):
        self.check_input_2d(x)
        return x @ self.weights