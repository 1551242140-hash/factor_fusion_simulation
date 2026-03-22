from .equal_weight import EqualWeightModel
from .ic_weight import ICWeightModel
from .icir_weight import ICIRWeightModel
from .lasso_model import LassoModel
try:
    from .deepfm_model import DeepFMModel
except ModuleNotFoundError:
    DeepFMModel = None

__all__ = [
    "EqualWeightModel",
    "ICWeightModel",
    "ICIRWeightModel",
    "LassoModel",
    "DeepFMModel",
]
