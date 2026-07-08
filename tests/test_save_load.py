from torchriver import RiverProject, load_river_model


def test_save_load_model(tmp_path):
    path = tmp_path / "model.triver"
    project = RiverProject()
    project.make_synthetic(days=90, station_codes=["A", "B"])
    project.use_model("river_cnn_lstm", horizons=[7], lookback=20, hidden_dim=8)
    project.train(epochs=1, batch_size=32, min_windows=3, verbose=False)
    project.save_model(str(path), include_recent_data=True)
    loaded = load_river_model(str(path))
    pred = loaded.predict("A", horizon=7)
    assert 0 <= pred["probability"] <= 1
