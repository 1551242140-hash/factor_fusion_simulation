import numpy as np
from sklearn.linear_model import Lasso

from models.base_model import BaseModel


class LassoModel(BaseModel):
    """
    Lasso 因子融合：
    自动学习稀疏权重
    """

    def __init__(self, config=None):
        super().__init__(model_name="lasso", config=config)
        self.model = None

    def fit(self, x_train, y_train, **kwargs):
        self.check_input_2d(x_train, y_train)

        self.model = Lasso(
            alpha=self.config.alpha,
            max_iter=self.config.max_iter,
            fit_intercept=self.config.fit_intercept,
        )

        self.model.fit(x_train, y_train)
        self.is_fitted = True
        return self

    def predict(self, x, **kwargs):
        self.check_input_2d(x)
        return self.model.predict(x)

    def get_feature_importance(self):
        return self.model.coef_