"""Save/load .triver model bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch


def save_project(project, path: str, include_recent_data: bool = True) -> str:
    """Save a RiverProject into a single .triver bundle."""
    output = Path(path)
    if output.suffix != ".triver":
        output = output.with_suffix(".triver")
    output.parent.mkdir(parents=True, exist_ok=True)

    bundle: Dict[str, Any] = {
        "format": "torchriver.triver",
        "version": "0.1.1",
        "title": project.title,
        "lang": project.lang,
        "direction": project.direction,
        "model_name": project.model_name,
        "model_kwargs": project.model_kwargs,
        "horizons": project.horizons,
        "lookback": project.lookback,
        "window_mode": project.window_mode,
        "legacy_sigmoid": project.legacy_sigmoid,
        "hidden_dim": project.hidden_dim,
        "dropout": project.dropout,
        "feature_cols": project.feature_cols,
        "scaler": project.scaler,
        "mapping": project.mapping,
        "station_names": project.station_names,
        "metadata": project.metadata,
        "training_history": project.training_history,
        "metrics": project.metrics,
        "state_dicts": {int(h): m.cpu().state_dict() for h, m in project.models.items()},
        "recent_data": project.data.copy() if include_recent_data and project.data is not None else None,
    }
    torch.save(bundle, output)
    return str(output)


def load_river_model(path: str):
    """Load a .triver bundle and return a ready-to-predict RiverProject."""
    from .models import build_model
    from .project import RiverProject

    bundle = torch.load(path, map_location="cpu", weights_only=False)
    project = RiverProject(title=bundle.get("title", "RiverProject"), lang=bundle.get("lang", "en"), direction=bundle.get("direction", "ltr"))
    project.model_name = bundle["model_name"]
    project.model_kwargs = bundle.get("model_kwargs", {}) or {}
    project.horizons = [int(h) for h in bundle["horizons"]]
    project.lookback = int(bundle["lookback"])
    project.window_mode = bundle.get("window_mode", "per_station")
    project.legacy_sigmoid = bool(bundle.get("legacy_sigmoid", False))
    project.hidden_dim = int(bundle.get("hidden_dim", 64))
    project.dropout = float(bundle.get("dropout", 0.0))
    project.feature_cols = list(bundle["feature_cols"])
    project.scaler = bundle.get("scaler")
    project.mapping = bundle.get("mapping", {}) or {}
    project.station_names = {str(k): str(v) for k, v in (bundle.get("station_names", {}) or {}).items()}
    project.metadata = bundle.get("metadata", {}) or {}
    project.training_history = bundle.get("training_history", {}) or {}
    project.metrics = bundle.get("metrics", {}) or {}
    project.data = bundle.get("recent_data")
    project.cleaned = project.data is not None
    project.device = project._resolve_device("auto")
    project.models = {}
    input_features = len(project.feature_cols)
    for h, state in bundle.get("state_dicts", {}).items():
        model = build_model(
            project.model_name,
            input_features=input_features,
            lookback=project.lookback,
            hidden_dim=project.hidden_dim,
            legacy_sigmoid=project.legacy_sigmoid,
            dropout=project.dropout,
            **project.model_kwargs,
        )
        model.load_state_dict(state)
        model.to(project.device)
        model.eval()
        project.models[int(h)] = model
    return project
