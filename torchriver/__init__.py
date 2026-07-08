"""TorchRiver: low-flow / drought forecasting for river time-series data."""

from .configs import RiverDataConfig, RiverModelConfig, RiverTrainConfig, RiverUIConfig, TorchRiverWorkflow
from .data import make_synthetic_data
from .models import MODEL_REGISTRY, RiverCNNLSTM, build_model
from .project import RiverProject
from .serialization import load_river_model

__version__ = "0.1.1"

__all__ = [
    "RiverProject",
    "load_river_model",
    "RiverDataConfig",
    "RiverModelConfig",
    "RiverTrainConfig",
    "RiverUIConfig",
    "TorchRiverWorkflow",
    "RiverCNNLSTM",
    "MODEL_REGISTRY",
    "build_model",
    "make_synthetic_data",
]
