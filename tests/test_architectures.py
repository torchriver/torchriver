import torch

from torchriver.models import build_model


def test_all_architectures_smoke():
    X = torch.randn(2, 20, 5)
    for name in ["mlp", "cnn", "lstm", "gru", "cnn_lstm", "river_cnn_lstm", "transformer"]:
        model = build_model(name, input_features=5, lookback=20, hidden_dim=8)
        out = model(X)
        assert out.shape == (2,)


def test_gradio_build_without_launch():
    from torchriver import RiverProject

    project = RiverProject()
    project.make_synthetic(days=90, station_codes=["A", "B"])
    project.use_model("river_cnn_lstm", horizons=[7], lookback=20, hidden_dim=8)
    project.train(epochs=1, batch_size=32, min_windows=3, verbose=False)
    demo = project.build_gradio(title="Test")
    assert demo is not None
