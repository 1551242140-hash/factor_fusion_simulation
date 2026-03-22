import numpy as np

from models.base_model import BaseModel


class EqualWeightModel(BaseModel):
    """
    等权因子融合：
    y_hat = mean(x_i)
    """

    def __init__(self, config=None):
        super().__init__(model_name="equal_weight", config=config)
        self.weights = None

    def fit(self, x_train, y_train=None, **kwargs):
        self.check_input_2d(x_train)
        K = x_train.shape[1]
        self.weights = np.ones(K) / K
        self.is_fitted = True
        return self

    def predict(self, x, **kwargs):
        self.check_input_2d(x)
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")
        return x @ self.weights