from torchriver import RiverProject

project = RiverProject(title="TorchRiver Synthetic Demo", lang="en")
project.make_synthetic(days=800, station_codes=["R001", "R002", "R003"])
print(project.df.head())
print(project.show_summary())

project.clean()
project.use_model(
    name="river_cnn_lstm",
    horizons=[7, 14, 30],
    lookback=30,
    device="auto",
    window_mode="per_station",
    balance_classes=True,
    hidden_dim=32,
)
project.train(epochs=2, batch_size=256, lr=0.001, verbose=True)

print(project.predict("R001", horizon=14))
print(project.predict_all(horizon=14))
project.save_model("synthetic_river_model.triver")
project.export_notebook_artifacts("synthetic_artifacts")
