"""High-level user API for TorchRiver."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd
import torch

from .data import (
    choose_feature_columns,
    clean_river_dataframe,
    find_data_file,
    fit_transform_features,
    load_kaggle_dataset,
    load_url as load_url_data,
    make_synthetic_data,
    make_windows,
    read_data_file,
    validate_for_training,
)
from .models import build_model
from .training import resolve_device, set_seed, train_one_model


class RiverProject:
    """Main TorchRiver project object.

    The class intentionally mirrors the original notebook workflow: load data,
    clean/map columns, choose numeric features, create sliding windows, train one
    model per horizon, save models, and serve predictions through Gradio.
    """

    def __init__(self, title: str = "River Low-Flow Early Warning System", lang: str = "en", direction: str = "ltr"):
        self.title = title
        self.lang = lang
        self.direction = direction
        self.raw_data: Optional[pd.DataFrame] = None
        self.data: Optional[pd.DataFrame] = None
        self.mapping: Dict[str, str] = {}
        self.station_names: Dict[str, str] = {}
        self.feature_cols: List[str] = []
        self.user_feature_cols: Optional[List[str]] = None
        self.scaler = None
        self.models: Dict[int, torch.nn.Module] = {}
        self.model_name = "river_cnn_lstm"
        self.horizons = [7, 14, 30]
        self.lookback = 30
        self.window_mode = "per_station"
        self.legacy_sigmoid = False
        self.hidden_dim = 64
        self.dropout = 0.0
        self.balance_classes = True
        self.model_kwargs: Dict[str, object] = {}
        self.custom_model = None
        self.device = self._resolve_device("auto")
        self.cleaned = False
        self.training_history: Dict[int, Dict[str, object]] = {}
        self.metrics: Dict[int, Dict[str, object]] = {}
        self.metadata: Dict[str, object] = {
            "library": "torchriver",
            "official_architecture": "river_cnn_lstm",
        }

    def _resolve_device(self, device: str = "auto"):
        return resolve_device(device)

    def _set_raw_data(self, df: pd.DataFrame, mapping: Optional[Dict[str, str]] = None, station_names: Optional[Dict[str, str]] = None):
        self.raw_data = df.copy()
        self.data = None
        self.cleaned = False
        self.scaler = None
        if mapping:
            self.mapping.update(mapping)
        if station_names:
            self.station_names.update({str(k): str(v) for k, v in station_names.items()})
        return self

    @property
    def df(self) -> pd.DataFrame:
        """Return the active dataframe for notebook-style workflows.

        After ``clean()`` this is the cleaned/training dataframe. Before
        cleaning it is the raw loaded dataframe, which keeps old notebook
        cells such as ``display(project.df.head())`` working immediately after
        ``load_kaggle(...)`` or ``make_synthetic(...)``.
        """
        if self.data is not None:
            return self.data
        if self.raw_data is not None:
            return self.raw_data
        raise ValueError("No data loaded yet. Use load_kaggle, load_file, load_folder, load_url, or make_synthetic first.")

    def show_summary(self) -> pd.DataFrame:
        """Return a compact dataframe summary suitable for notebook display."""
        df = self.df
        rows = [
            {"item": "rows", "value": int(len(df))},
            {"item": "columns", "value": int(len(df.columns))},
            {"item": "cleaned", "value": bool(self.cleaned)},
        ]
        if "station_code" in df.columns:
            rows.append({"item": "stations", "value": int(df["station_code"].astype(str).nunique())})
        elif "station" in df.columns:
            rows.append({"item": "stations", "value": int(df["station"].astype(str).nunique())})
        if "date" in df.columns:
            dates = pd.to_datetime(df["date"], errors="coerce")
            if dates.notna().any():
                rows.extend([
                    {"item": "date_min", "value": dates.min().date().isoformat()},
                    {"item": "date_max", "value": dates.max().date().isoformat()},
                ])
        if "target_lowflow" in df.columns:
            dist = df["target_lowflow"].value_counts(dropna=False).sort_index().to_dict()
            rows.append({"item": "target_lowflow_distribution", "value": dist})
        if self.feature_cols:
            rows.append({"item": "feature_cols", "value": ", ".join(self.feature_cols)})
        if self.mapping:
            rows.append({"item": "mapping", "value": self.mapping})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Loading methods
    # ------------------------------------------------------------------
    def load_kaggle(
        self,
        dataset_url: str,
        nrows: Optional[int] = None,
        mapping: Optional[Dict[str, str]] = None,
        station_names: Optional[Dict[str, str]] = None,
        fallback_synthetic: bool = False,
        cache_dir: str = "~/.cache/torchriver",
    ):
        """Load a Kaggle dataset securely using env vars, ~/.kaggle, or prompt-based auth."""
        try:
            df = load_kaggle_dataset(dataset_url, cache_dir=cache_dir, nrows=nrows)
        except Exception:
            if not fallback_synthetic:
                raise
            df = make_synthetic_data(days=600, station_names=station_names)
        return self._set_raw_data(df, mapping=mapping, station_names=station_names)

    def load_folder(self, folder: str, nrows: Optional[int] = None, mapping: Optional[Dict[str, str]] = None, station_names: Optional[Dict[str, str]] = None):
        path = find_data_file(folder)
        df = read_data_file(path, nrows=nrows)
        self.metadata["loaded_file"] = str(path)
        return self._set_raw_data(df, mapping=mapping, station_names=station_names)

    def load_file(self, path: str, nrows: Optional[int] = None, mapping: Optional[Dict[str, str]] = None, station_names: Optional[Dict[str, str]] = None):
        df = read_data_file(path, nrows=nrows)
        self.metadata["loaded_file"] = str(path)
        return self._set_raw_data(df, mapping=mapping, station_names=station_names)

    def load_url(self, url: str, nrows: Optional[int] = None, mapping: Optional[Dict[str, str]] = None, station_names: Optional[Dict[str, str]] = None):
        df = load_url_data(url, nrows=nrows)
        self.metadata["loaded_url"] = url
        return self._set_raw_data(df, mapping=mapping, station_names=station_names)

    def make_synthetic(
        self,
        days: int = 600,
        station_codes: Optional[Sequence[str]] = None,
        station_names: Optional[Dict[str, str]] = None,
        column_names: Optional[Dict[str, str]] = None,
        seed: int = 42,
    ):
        df = make_synthetic_data(days=days, station_codes=station_codes, station_names=station_names, column_names=column_names, seed=seed)
        mapping = None
        if column_names:
            mapping = {k: v for k, v in column_names.items()}
        return self._set_raw_data(df, mapping=mapping, station_names=station_names)

    # ------------------------------------------------------------------
    # Cleaning and features
    # ------------------------------------------------------------------
    def clean(self):
        if self.raw_data is None:
            raise ValueError("No data loaded. Use load_kaggle, load_folder, load_file, load_url, or make_synthetic first.")
        cleaned, actual_mapping, observed_station_names = clean_river_dataframe(
            self.raw_data,
            mapping=self.mapping,
            station_names=self.station_names,
        )
        self.data = cleaned
        self.mapping = actual_mapping or self.mapping
        self.station_names = {str(k): str(v) for k, v in observed_station_names.items()}
        self.cleaned = True
        self.feature_cols = choose_feature_columns(self.data, self.user_feature_cols)
        self.metadata["rows"] = int(len(self.data))
        self.metadata["stations"] = int(self.data["station_code"].nunique())
        self.metadata["target_distribution"] = self.data["target_lowflow"].value_counts().sort_index().to_dict()
        return self

    def set_features(self, features: Sequence[str]):
        self.user_feature_cols = list(features)
        if self.data is not None:
            self.feature_cols = choose_feature_columns(self.data, self.user_feature_cols)
        return self

    # ------------------------------------------------------------------
    # Model and training
    # ------------------------------------------------------------------
    def use_model(
        self,
        name: str = "river_cnn_lstm",
        horizons: Optional[Sequence[int]] = None,
        lookback: int = 30,
        device: str = "auto",
        window_mode: str = "per_station",
        balance_classes: bool = True,
        legacy_sigmoid: bool = False,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        custom_model: Optional[torch.nn.Module] = None,
        **model_kwargs: object,
    ):
        normalized_name = str(name).lower().strip()
        if normalized_name == "elbe_cnn_lstm":
            # Backward compatibility for old saved notebooks; new projects use river_cnn_lstm.
            self.metadata["alias_warning"] = "A legacy architecture alias was normalized to river_cnn_lstm."
            normalized_name = "river_cnn_lstm"
        self.model_name = normalized_name
        self.horizons = [int(h) for h in (horizons or [7, 14, 30])]
        self.lookback = int(lookback)
        self.device = self._resolve_device(device)
        self.window_mode = window_mode
        self.balance_classes = bool(balance_classes)
        self.legacy_sigmoid = bool(legacy_sigmoid)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.custom_model = custom_model
        self.model_kwargs = dict(model_kwargs)
        return self

    def _ensure_ready_for_training(self, min_windows: int = 5):
        if not self.cleaned:
            self.clean()
        assert self.data is not None
        self.feature_cols = choose_feature_columns(self.data, self.user_feature_cols)
        validate_for_training(self.data, self.feature_cols, self.lookback, self.horizons, min_windows=min_windows)

    def train(
        self,
        epochs: int = 2,
        batch_size: int = 512,
        lr: float = 0.001,
        validation_split: float = 0.2,
        balance_classes: Optional[bool] = None,
        seed: int = 42,
        min_windows: int = 5,
        verbose: bool = True,
    ):
        self._ensure_ready_for_training(min_windows=min_windows)
        assert self.data is not None
        set_seed(seed)
        scaled_df, self.scaler = fit_transform_features(self.data, self.feature_cols, scaler=None)
        actual_balance = self.balance_classes if balance_classes is None else bool(balance_classes)
        self.models = {}
        self.training_history = {}
        self.metrics = {}
        input_dim = len(self.feature_cols)

        if verbose:
            print(f"Training on device: {self.device}")
            print(f"Features ({input_dim}): {self.feature_cols}")
            print(f"Window mode: {self.window_mode}")

        for horizon in self.horizons:
            X, y = make_windows(scaled_df, self.feature_cols, lookback=self.lookback, horizon=int(horizon), window_mode=self.window_mode)
            if len(X) < min_windows:
                raise ValueError(
                    f"Only {len(X)} windows are available for horizon={horizon}. Increase data rows or reduce lookback/horizon."
                )
            if len(np.unique(y.astype(int))) < 2:
                raise ValueError(
                    f"Horizon {horizon} windows contain only one class. Check target distribution or use more data."
                )
            if verbose:
                print(f"\nTRAINING MODEL FOR HORIZON: +{horizon} DAYS | windows={len(X)}")
            model = build_model(
                self.model_name,
                input_features=input_dim,
                lookback=self.lookback,
                hidden_dim=self.hidden_dim,
                legacy_sigmoid=self.legacy_sigmoid,
                dropout=self.dropout,
                custom_model=self.custom_model,
                **self.model_kwargs,
            )
            info = train_one_model(
                model,
                X,
                y,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                validation_split=validation_split,
                balance_classes=actual_balance,
                seed=seed,
                device=self.device,
                legacy_sigmoid=self.legacy_sigmoid,
                verbose=verbose,
            )
            model.eval()
            self.models[int(horizon)] = model.to(self.device)
            self.training_history[int(horizon)] = info
            self.metrics[int(horizon)] = info.get("metrics", {})
            if verbose:
                print(f"Metrics +{horizon}: {self.metrics[int(horizon)]}")

        self.metadata["trained"] = True
        self.metadata["feature_cols"] = self.feature_cols
        self.metadata["lookback"] = self.lookback
        self.metadata["horizons"] = self.horizons
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def _parse_station_code(self, station: Union[str, int]) -> str:
        if self.data is None:
            raise ValueError("No recent data is available for prediction. Save with include_recent_data=True or load data first.")
        text = str(station).strip()
        # Common UI patterns: "501060 - DRESDEN" or "DRESDEN (501060)".
        paren = re.findall(r"\(([^()]+)\)", text)
        candidates = [text]
        if paren:
            candidates.append(paren[-1].strip())
        if " - " in text:
            candidates.append(text.split(" - ", 1)[0].strip())
        if " +" in text:
            candidates.append(text.split(" +", 1)[0].strip())
        station_codes = self.data["station_code"].astype(str).unique().tolist()
        for candidate in candidates:
            if candidate in station_codes:
                return candidate
        # Fall back to startswith/numeric extraction.
        digits = re.findall(r"\d+", text)
        for d in digits:
            for code in station_codes:
                if str(code).startswith(d) or d.startswith(str(code)):
                    return str(code)
        # Name lookup.
        lower = text.lower()
        matches = self.data[self.data["station"].astype(str).str.lower().str.contains(lower, regex=False, na=False)]
        if not matches.empty:
            return str(matches["station_code"].iloc[0])
        raise ValueError(f"Station not found: {station}")

    def _recent_window(self, station: Union[str, int]) -> tuple[str, pd.DataFrame]:
        if self.data is None:
            raise ValueError("No data is available for prediction")
        if self.scaler is None:
            raise ValueError("No scaler is available. Train a model or load a .triver bundle first.")
        code = self._parse_station_code(station)
        station_df = self.data[self.data["station_code"].astype(str) == code].sort_values("date")
        if len(station_df) < self.lookback:
            raise ValueError(f"Insufficient data for station {code}: need {self.lookback}, got {len(station_df)}")
        recent = station_df.tail(self.lookback).copy()
        values = self.scaler.transform(recent[self.feature_cols])
        recent_scaled = recent.copy()
        recent_scaled[self.feature_cols] = values
        return code, recent_scaled

    def predict(self, station: Union[str, int], horizon: int = 14) -> Dict[str, object]:
        horizon = int(horizon)
        if horizon not in self.models:
            raise ValueError(f"No trained/loaded model for horizon {horizon}. Available: {sorted(self.models)}")
        code, recent = self._recent_window(station)
        X = torch.tensor(recent[self.feature_cols].to_numpy(dtype=np.float32), dtype=torch.float32).unsqueeze(0).to(self.device)
        model = self.models[horizon].to(self.device)
        model.eval()
        with torch.no_grad():
            raw = model(X)
            prob = raw if self.legacy_sigmoid else torch.sigmoid(raw)
            probability = float(prob.detach().cpu().reshape(-1)[0].item())
        name = self.station_names.get(str(code)) or str(recent["station"].iloc[-1])
        status = "DROUGHT WARNING" if probability >= 0.5 else "NORMAL FLOW"
        last_date = pd.to_datetime(recent["date"].iloc[-1]).date().isoformat()
        return {
            "station_code": str(code),
            "station_name": str(name),
            "horizon": horizon,
            "probability": probability,
            "status": status,
            "last_date": last_date,
        }

    def predict_all(self, horizon: int = 14) -> pd.DataFrame:
        if self.data is None:
            raise ValueError("No data available for prediction")
        rows = []
        errors = []
        for code in sorted(self.data["station_code"].astype(str).unique()):
            try:
                rows.append(self.predict(code, horizon=horizon))
            except Exception as exc:
                errors.append({"station_code": code, "error": str(exc)})
        if not rows and errors:
            raise ValueError(f"Prediction failed for all stations: {errors[:3]}")
        df = pd.DataFrame(rows)
        if not df.empty:
            std = float(df["probability"].std(ddof=0)) if len(df) > 1 else 0.0
            if len(df) > 1 and std < 1e-6:
                print(
                    "Warning: predictions are almost constant. Check target distribution, feature variance, class imbalance, "
                    "window_mode='per_station', lr/epochs, and BCEWithLogitsLoss."
                )
        return df

    def diagnose_predictions(self, horizon: int = 14) -> Dict[str, object]:
        pred = self.predict_all(horizon=horizon)
        if pred.empty:
            raise ValueError("No predictions available")
        probs = pred["probability"].astype(float)
        assert self.data is not None
        station_counts = self.data.groupby("station_code").agg(
            last_date=("date", "max"),
            days=("date", "count"),
        ).reset_index()
        report = {
            "horizon": int(horizon),
            "min_probability": float(probs.min()),
            "max_probability": float(probs.max()),
            "mean_probability": float(probs.mean()),
            "std_probability": float(probs.std(ddof=0)),
            "all_predictions_identical": bool(probs.nunique() <= 1),
            "almost_constant": bool(float(probs.std(ddof=0)) < 1e-6 if len(probs) > 1 else True),
            "station_data": station_counts.assign(last_date=lambda d: d["last_date"].dt.date.astype(str)).to_dict(orient="records"),
            "suggestions": [],
        }
        if report["almost_constant"]:
            warning = "Warning: predictions are almost constant. Check target distribution, feature variance, or class imbalance."
            report["warning"] = warning
            report["suggestions"] = [
                "Use balance_classes=True",
                "Check target distribution",
                "Check feature variance",
                "Use window_mode='per_station'",
                "Increase epochs or reduce lr",
                "Use BCEWithLogitsLoss (legacy_sigmoid=False)",
            ]
            print(warning)
        return report

    def station_options(self) -> List[str]:
        if self.data is None:
            return []
        tmp = self.data.groupby("station_code")["station"].first().reset_index()
        return [f"{row.station_code} - {row.station}" for row in tmp.itertuples(index=False)]

    # ------------------------------------------------------------------
    # Serialization and notebook-style artifact export
    # ------------------------------------------------------------------
    def save_model(self, path: str = "river_warning_model.triver", include_recent_data: bool = True) -> str:
        from .serialization import save_project

        if not self.models:
            raise ValueError("No trained models to save")
        return save_project(self, path, include_recent_data=include_recent_data)

    def export_notebook_artifacts(self, folder: str = "production_artifacts") -> str:
        """Export files similar to the original notebook."""
        if not self.models:
            raise ValueError("No trained models to export")
        output = Path(folder)
        output.mkdir(parents=True, exist_ok=True)
        input_dim = len(self.feature_cols)
        dummy = torch.randn(1, self.lookback, input_dim).to(self.device)
        for h, model in self.models.items():
            model = model.to(self.device).eval()
            traced = torch.jit.trace(model, dummy)
            traced.save(str(output / f"production_model_{h}d.pt"))
        joblib.dump(self.feature_cols, output / "feature_cols.joblib")
        joblib.dump(self.scaler, output / "production_scaler.joblib")
        joblib.dump(
            {
                "architecture": self.model_name,
                "horizons": self.horizons,
                "lookback": self.lookback,
                "feature_cols": self.feature_cols,
                "mapping": self.mapping,
                "station_names": self.station_names,
                "metrics": self.metrics,
            },
            output / "metadata.joblib",
        )
        return str(output)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def launch(self, title: Optional[str] = None, share: bool = False, api: bool = True, **kwargs):
        from .ui import build_gradio_app

        demo = build_gradio_app(self, title=title or self.title, lang=self.lang, direction=self.direction, output_mode=kwargs.pop("output_mode", "text"))
        return demo.launch(share=share, **kwargs)

    def launch_river_style(
        self,
        title: Optional[str] = None,
        lang: Optional[str] = None,
        direction: Optional[str] = None,
        labels: Optional[Dict[str, str]] = None,
        logo: Optional[str] = None,
        share: bool = False,
        api: bool = True,
        output_mode: str = "text",
        **kwargs,
    ):
        from .ui import build_gradio_app

        demo = build_gradio_app(
            self,
            title=title or self.title,
            lang=lang or self.lang,
            direction=direction or self.direction,
            labels=labels,
            logo=logo,
            output_mode=output_mode,
        )
        return demo.launch(share=share, **kwargs)

    def build_gradio(self, **kwargs):
        from .ui import build_gradio_app

        return build_gradio_app(self, **kwargs)

    # ------------------------------------------------------------------
    # Plotting wrappers
    # ------------------------------------------------------------------
    def plot_discharge(self, station: str):
        from .plotting import plot_discharge

        if self.data is None:
            raise ValueError("No data loaded")
        return plot_discharge(self.data, station=station, station_names=self.station_names)

    def plot_target_distribution(self):
        from .plotting import plot_target_distribution

        if self.data is None:
            raise ValueError("No data loaded")
        return plot_target_distribution(self.data)

    def plot_training_curves(self):
        from .plotting import plot_training_curves

        return plot_training_curves(self.training_history)

    def plot_predictions(self, horizon: int = 14):
        from .plotting import plot_predictions

        return plot_predictions(self.predict_all(horizon=horizon), horizon=horizon)

    def plot_station_summary(self):
        from .plotting import plot_station_summary

        if self.data is None:
            raise ValueError("No data loaded")
        return plot_station_summary(self.data)


def load_river_model(path: str):
    from .serialization import load_river_model as _load

    return _load(path)
