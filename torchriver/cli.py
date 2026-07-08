"""Command-line helpers for TorchRiver."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .project import RiverProject


def smoke() -> None:
    """Print package information; useful after pip install."""
    print(f"torchriver {__version__} installed successfully")


def synthetic_demo() -> None:
    """Train a tiny synthetic demo and optionally save a .triver model."""
    parser = argparse.ArgumentParser(description="Run a tiny TorchRiver synthetic training demo.")
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--output", type=str, default="", help="Optional .triver output path")
    args = parser.parse_args()

    project = RiverProject(title="TorchRiver synthetic demo")
    project.make_synthetic(days=args.days, station_codes=["R001", "R002"])
    project.use_model("river_cnn_lstm", horizons=[7], lookback=14, hidden_dim=16)
    project.train(epochs=args.epochs, batch_size=128, min_windows=3, verbose=False)
    result = project.predict(station="R001", horizon=7)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output:
        output = Path(args.output)
        project.save_model(output, include_recent_data=True)
        print(f"saved: {output}")


if __name__ == "__main__":
    smoke()
