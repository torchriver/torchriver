from torchriver import RiverProject


def test_train_one_epoch():
    project = RiverProject()
    project.make_synthetic(days=90, station_codes=["A", "B", "C"])
    project.use_model("river_cnn_lstm", horizons=[7], lookback=20, hidden_dim=8)
    project.train(epochs=1, batch_size=32, min_windows=3, verbose=False)
    assert 7 in project.models
    assert 7 in project.metrics
