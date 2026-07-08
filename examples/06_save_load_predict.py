from torchriver import RiverProject, load_river_model

project = RiverProject()
project.make_synthetic(days=700, station_codes=["R001", "R002"])
project.clean().use_model("river_cnn_lstm", horizons=[14], lookback=30)
project.train(epochs=1, batch_size=128, verbose=False)
project.save_model("river_model.triver", include_recent_data=True)

loaded = load_river_model("river_model.triver")
print(loaded.predict("R001", horizon=14))
print(loaded.predict_all(horizon=14))
