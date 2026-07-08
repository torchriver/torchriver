"""Matplotlib plots for TorchRiver projects."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


def plot_discharge(df: pd.DataFrame, station: str, station_names: Optional[dict] = None):
    code = str(station)
    station_df = df[df["station_code"].astype(str) == code].sort_values("date")
    if station_df.empty:
        matches = df[df["station"].astype(str).str.contains(code, case=False, na=False)].sort_values("date")
        station_df = matches
    if station_df.empty:
        raise ValueError(f"Station not found: {station}")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(station_df["date"], station_df["discharge_m3s"], label="Discharge")
    if "low_flow_q10_threshold_m3s" in station_df.columns:
        ax.plot(station_df["date"], station_df["low_flow_q10_threshold_m3s"], label="Low-flow threshold")
    name = station_df["station"].iloc[0] if "station" in station_df else code
    ax.set_title(f"Discharge - {name} ({station_df['station_code'].iloc[0]})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Discharge (m³/s)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_target_distribution(df: pd.DataFrame):
    counts = df["target_lowflow"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar([str(x) for x in counts.index], counts.values)
    ax.set_title("Target low-flow distribution")
    ax.set_xlabel("target_lowflow")
    ax.set_ylabel("Rows")
    fig.tight_layout()
    return fig


def plot_training_curves(training_history: dict):
    fig, ax = plt.subplots(figsize=(8, 4))
    for horizon, info in sorted(training_history.items(), key=lambda item: int(item[0])):
        losses = info.get("losses", []) if isinstance(info, dict) else []
        if losses:
            ax.plot(range(1, len(losses) + 1), losses, label=f"+{horizon} days")
    ax.set_title("Training loss curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_predictions(prediction_df: pd.DataFrame, horizon: int):
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = prediction_df["station_code"].astype(str)
    ax.bar(labels, prediction_df["probability"])
    ax.set_title(f"Predicted low-flow probability (+{horizon} days)")
    ax.set_xlabel("Station")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()
    return fig


def plot_station_summary(df: pd.DataFrame):
    summary = df.groupby("station_code").agg(
        station=("station", "first"),
        rows=("date", "count"),
        mean_discharge=("discharge_m3s", "mean"),
        low_flow_rate=("target_lowflow", "mean"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = summary["station_code"].astype(str)
    ax.bar(labels, summary["low_flow_rate"])
    ax.set_title("Low-flow rate by station")
    ax.set_xlabel("Station")
    ax.set_ylabel("Low-flow rate")
    ax.set_ylim(0, 1)
    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()
    return fig
