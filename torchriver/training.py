"""Training utilities for TorchRiver."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    # Small tabular/time-series batches are often faster and more deterministic with one CPU thread.
    torch.set_num_threads(int(__import__("os").environ.get("TORCHRIVER_NUM_THREADS", "1")))
except Exception:
    pass
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler


class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _split_indices(n: int, validation_split: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if n < 2:
        raise ValueError("At least two windows are required for training")
    validation_split = float(validation_split)
    validation_split = max(0.0, min(0.9, validation_split))
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    val_size = max(1, int(round(n * validation_split))) if validation_split > 0 else 0
    if val_size >= n:
        val_size = n - 1
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    if len(train_idx) == 0:
        train_idx = indices
        val_idx = np.array([], dtype=int)
    return train_idx, val_idx


def _loader_for_subset(dataset: WindowDataset, indices: np.ndarray, batch_size: int, balance_classes: bool, seed: int) -> DataLoader:
    subset = Subset(dataset, indices.tolist())
    if balance_classes and len(indices) > 0:
        labels = dataset.y[indices].numpy().astype(int)
        counts = np.bincount(labels, minlength=2).astype(float)
        if counts.min() > 0:
            class_weights = 1.0 / counts
            sample_weights = class_weights[labels]
            sampler = WeightedRandomSampler(sample_weights.tolist(), num_samples=len(sample_weights), replacement=True)
            return DataLoader(subset, batch_size=batch_size, sampler=sampler)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(subset, batch_size=batch_size, shuffle=True, generator=gen)


def compute_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> Dict[str, object]:
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).astype(float)
    y_pred = (probabilities >= 0.5).astype(int)
    metrics: Dict[str, object] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else None
    except Exception:
        metrics["roc_auc"] = None
    return metrics


def train_one_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 2,
    batch_size: int = 512,
    lr: float = 0.001,
    validation_split: float = 0.2,
    balance_classes: bool = True,
    seed: int = 42,
    device: Optional[torch.device] = None,
    legacy_sigmoid: bool = False,
    verbose: bool = True,
) -> Dict[str, object]:
    """Train a binary classifier and return losses/metrics."""
    if len(X) == 0:
        raise ValueError("No windows available for training")
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("Training windows contain NaN or Inf")
    if np.isnan(y).any() or np.isinf(y).any():
        raise ValueError("Training labels contain NaN or Inf")
    set_seed(seed)
    device = device or resolve_device("auto")
    model.to(device)
    dataset = WindowDataset(X, y)
    train_idx, val_idx = _split_indices(len(dataset), validation_split, seed)
    train_loader = _loader_for_subset(dataset, train_idx, batch_size, balance_classes, seed)

    if legacy_sigmoid:
        criterion = nn.BCELoss()
    else:
        labels = y[train_idx]
        pos = float((labels == 1).sum())
        neg = float((labels == 0).sum())
        pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device) if balance_classes and pos > 0 and neg > 0 else None
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    for epoch in range(int(epochs)):
        model.train()
        running = 0.0
        batches = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError("Training stopped because loss became NaN/Inf. Check feature scaling, target distribution, and learning rate.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running += float(loss.item())
            batches += 1
        avg_loss = running / max(batches, 1)
        losses.append(avg_loss)
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f}")

    model.eval()
    eval_indices = val_idx if len(val_idx) > 0 else train_idx
    eval_loader = DataLoader(Subset(dataset, eval_indices.tolist()), batch_size=batch_size, shuffle=False)
    probs = []
    truths = []
    with torch.no_grad():
        for X_batch, y_batch in eval_loader:
            outputs = model(X_batch.to(device))
            batch_probs = outputs if legacy_sigmoid else torch.sigmoid(outputs)
            probs.extend(batch_probs.detach().cpu().numpy().tolist())
            truths.extend(y_batch.numpy().tolist())
    metrics = compute_metrics(np.asarray(truths), np.asarray(probs))
    return {
        "losses": losses,
        "metrics": metrics,
        "train_windows": int(len(train_idx)),
        "validation_windows": int(len(val_idx)),
        "final_loss": float(losses[-1]) if losses else None,
    }
