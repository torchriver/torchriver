from torchriver import RiverProject


def test_predict_and_predict_all_not_constant_shape():
    project = RiverProject()
    project.make_synthetic(days=100, station_codes=["A", "B", "C"])
    project.use_model("river_cnn_lstm", horizons=[7], lookback=20, hidden_dim=8)
    project.train(epochs=1, batch_size=32, min_windows=3, verbose=False)
    one = project.predict("A", horizon=7)
    assert 0 <= one["probability"] <= 1
    all_pred = project.predict_all(horizon=7)
    assert set(["station_code", "station_name", "horizon", "probability", "status", "last_date"]).issubset(all_pred.columns)
    assert len(all_pred) == 3
    report = project.diagnose_predictions(horizon=7)
    assert "std_probability" in report
