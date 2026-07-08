import torch
import torch.nn as nn

from torchriver import RiverProject


class TinyCustomRiverModel(nn.Module):
    def __init__(self, input_features: int, lookback: int = 30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features * lookback, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


project = RiverProject(title="Custom TorchRiver model")
project.make_synthetic(days=120)
project.clean()
model = TinyCustomRiverModel(input_features=len(project.feature_cols), lookback=30)
project.use_model("custom", custom_model=model, horizons=[7], lookback=30, legacy_sigmoid=False)
project.train(epochs=1, batch_size=64)
print(project.predict_all(horizon=7))
