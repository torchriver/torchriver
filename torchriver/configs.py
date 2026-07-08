"""Configuration objects for TorchRiver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class RiverDataConfig:
    """Configuration for loading and normalizing river data."""

    source: str = "synthetic"
    path: Optional[str] = None
    dataset_url: Optional[str] = None
    nrows: Optional[int] = None
    mapping: Optional[Dict[str, str]] = None
    station_names: Optional[Dict[str, str]] = None
    fallback_synthetic: bool = True
    synthetic_days: int = 240
    synthetic_station_codes: List[str] = field(default_factory=lambda: ["R001", "R002", "R003"])
    column_names: Optional[Dict[str, str]] = None


@dataclass
class RiverModelConfig:
    """Configuration for a TorchRiver model family."""

    name: str = "river_cnn_lstm"
    horizons: List[int] = field(default_factory=lambda: [7, 14, 30])
    lookback: int = 30
    window_mode: str = "per_station"
    device: str = "auto"
    legacy_sigmoid: bool = False
    hidden_dim: int = 64
    dropout: float = 0.0
    balance_classes: bool = True
    model_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RiverTrainConfig:
    """Configuration for training."""

    epochs: int = 2
    batch_size: int = 512
    lr: float = 0.001
    validation_split: float = 0.2
    balance_classes: Optional[bool] = None
    seed: int = 42
    min_windows: int = 5
    verbose: bool = True


@dataclass
class RiverUIConfig:
    """Configuration for the Gradio interface."""

    title: str = "River Low-Flow Early Warning System"
    lang: str = "en"
    direction: str = "ltr"
    labels: Dict[str, str] = field(default_factory=dict)
    logo: Optional[str] = None
    share: bool = False
    api: bool = True
    output_mode: str = "text"


@dataclass
class TorchRiverWorkflow:
    """Advanced workflow wrapper combining data, model, training, and UI configs."""

    data: RiverDataConfig
    model: RiverModelConfig = field(default_factory=RiverModelConfig)
    train_config: RiverTrainConfig = field(default_factory=RiverTrainConfig)
    ui: RiverUIConfig = field(default_factory=RiverUIConfig)

    def run(self):
        """Run loading, cleaning, model selection, and training. Returns the project."""
        from .project import RiverProject

        project = RiverProject(title=self.ui.title, lang=self.ui.lang, direction=self.ui.direction)
        if self.data.source == "kaggle":
            project.load_kaggle(
                self.data.dataset_url or self.data.path or "",
                nrows=self.data.nrows,
                mapping=self.data.mapping,
                station_names=self.data.station_names,
                fallback_synthetic=self.data.fallback_synthetic,
            )
        elif self.data.source == "folder":
            project.load_folder(self.data.path or "", nrows=self.data.nrows, mapping=self.data.mapping, station_names=self.data.station_names)
        elif self.data.source == "file":
            project.load_file(self.data.path or "", nrows=self.data.nrows, mapping=self.data.mapping, station_names=self.data.station_names)
        elif self.data.source == "url":
            project.load_url(self.data.dataset_url or self.data.path or "", nrows=self.data.nrows, mapping=self.data.mapping, station_names=self.data.station_names)
        elif self.data.source == "synthetic":
            project.make_synthetic(
                days=self.data.synthetic_days,
                station_codes=self.data.synthetic_station_codes,
                station_names=self.data.station_names,
                column_names=self.data.column_names,
            )
        else:
            raise ValueError(f"Unknown data source: {self.data.source!r}")

        project.clean()
        project.use_model(
            self.model.name,
            horizons=self.model.horizons,
            lookback=self.model.lookback,
            device=self.model.device,
            window_mode=self.model.window_mode,
            balance_classes=self.model.balance_classes,
            legacy_sigmoid=self.model.legacy_sigmoid,
            hidden_dim=self.model.hidden_dim,
            dropout=self.model.dropout,
            **self.model.model_kwargs,
        )
        project.train(
            epochs=self.train_config.epochs,
            batch_size=self.train_config.batch_size,
            lr=self.train_config.lr,
            validation_split=self.train_config.validation_split,
            balance_classes=self.train_config.balance_classes,
            seed=self.train_config.seed,
            min_windows=self.train_config.min_windows,
            verbose=self.train_config.verbose,
        )
        return project
