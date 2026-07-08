"""Neural architectures used by TorchRiver.

All models accept tensors shaped ``(batch, lookback, features)`` and return a
single drought/low-flow risk score per sample. With ``legacy_sigmoid=False`` the
returned value is a logit. With ``legacy_sigmoid=True`` the returned value is a
probability, matching the original notebook's Sigmoid + BCELoss pattern.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn as nn


class RiverCNNLSTM(nn.Module):
    """Notebook-derived Conv1D + ReLU + MaxPool + LSTM + Dense model."""

    def __init__(self, input_features: int, hidden_dim: int = 64, legacy_sigmoid: bool = False, dropout: float = 0.0, **_: object):
        super().__init__()
        self.legacy_sigmoid = legacy_sigmoid
        self.conv1 = nn.Conv1d(in_channels=input_features, out_channels=32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(input_size=32, hidden_size=hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        logits = self.fc(self.dropout(last_hidden)).squeeze(-1)
        return self.sigmoid(logits) if self.legacy_sigmoid else logits


class MLPModel(nn.Module):
    def __init__(self, input_features: int, lookback: int = 30, hidden_dim: int = 64, legacy_sigmoid: bool = False, dropout: float = 0.0):
        super().__init__()
        self.legacy_sigmoid = legacy_sigmoid
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features * lookback, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout else nn.Identity(),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x).squeeze(-1)
        return self.sigmoid(logits) if self.legacy_sigmoid else logits


class CNNModel(nn.Module):
    def __init__(self, input_features: int, hidden_dim: int = 64, legacy_sigmoid: bool = False, dropout: float = 0.0, **_: object):
        super().__init__()
        self.legacy_sigmoid = legacy_sigmoid
        self.conv = nn.Sequential(
            nn.Conv1d(input_features, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout) if dropout else nn.Identity(),
            nn.Linear(64, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.fc(self.conv(x.transpose(1, 2))).squeeze(-1)
        return self.sigmoid(logits) if self.legacy_sigmoid else logits


class LSTMModel(nn.Module):
    def __init__(self, input_features: int, hidden_dim: int = 64, legacy_sigmoid: bool = False, dropout: float = 0.0, **_: object):
        super().__init__()
        self.legacy_sigmoid = legacy_sigmoid
        self.rnn = nn.LSTM(input_features, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        logits = self.fc(self.drop(out[:, -1, :])).squeeze(-1)
        return self.sigmoid(logits) if self.legacy_sigmoid else logits


class GRUModel(nn.Module):
    def __init__(self, input_features: int, hidden_dim: int = 64, legacy_sigmoid: bool = False, dropout: float = 0.0, **_: object):
        super().__init__()
        self.legacy_sigmoid = legacy_sigmoid
        self.rnn = nn.GRU(input_features, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        logits = self.fc(self.drop(out[:, -1, :])).squeeze(-1)
        return self.sigmoid(logits) if self.legacy_sigmoid else logits


class TransformerModel(nn.Module):
    def __init__(self, input_features: int, hidden_dim: int = 64, legacy_sigmoid: bool = False, dropout: float = 0.0, nhead: int = 4, num_layers: int = 1, **_: object):
        super().__init__()
        self.legacy_sigmoid = legacy_sigmoid
        # nhead must divide hidden_dim. Fall back to 1 when the user supplies an incompatible value.
        if hidden_dim % nhead != 0:
            nhead = 1
        self.input_proj = nn.Linear(input_features, hidden_dim)
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, batch_first=True, dropout=dropout)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.encoder(h)
        logits = self.fc(h[:, -1, :]).squeeze(-1)
        return self.sigmoid(logits) if self.legacy_sigmoid else logits


# Public architectures and backward-compatible aliases.
MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "river_cnn_lstm": RiverCNNLSTM,
    "elbe_cnn_lstm": RiverCNNLSTM,
    "cnn_lstm": RiverCNNLSTM,
    "mlp": MLPModel,
    "cnn": CNNModel,
    "lstm": LSTMModel,
    "gru": GRUModel,
    "transformer": TransformerModel,
}


def build_model(
    name: str,
    input_features: int,
    lookback: int = 30,
    hidden_dim: int = 64,
    legacy_sigmoid: bool = False,
    dropout: float = 0.0,
    custom_model: Optional[nn.Module] = None,
    **kwargs: object,
) -> nn.Module:
    """Build a model by name."""
    normalized = name.lower().strip()
    if normalized == "custom":
        if custom_model is None:
            raise ValueError("custom model requested, but no custom_model was provided")
        return custom_model
    if normalized not in MODEL_REGISTRY:
        raise ValueError(f"Unknown architecture {name!r}. Available: {sorted(MODEL_REGISTRY)} + ['custom']")
    cls = MODEL_REGISTRY[normalized]
    return cls(
        input_features=input_features,
        lookback=lookback,
        hidden_dim=hidden_dim,
        legacy_sigmoid=legacy_sigmoid,
        dropout=dropout,
        **kwargs,
    )
