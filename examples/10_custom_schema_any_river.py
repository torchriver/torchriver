from torchriver import RiverProject

# Example for a file whose columns do not match TorchRiver's defaults.
mapping = {
    "date": "measurement_date",
    "station": "gauge_id",
    "station_name": "gauge_name",
    "discharge": "flow",
}
station_names = {"1001": "Station A", "1002": "Station B"}

project = RiverProject(title="Any River Custom Schema")
project.load_file("any_river.csv", mapping=mapping, station_names=station_names)
project.clean()
project.set_features(["discharge_m3s"])  # add more numeric feature names after cleaning if available
project.use_model("river_cnn_lstm", horizons=[7, 14], lookback=20)
project.train(epochs=2, batch_size=128)
print(project.predict_all(14))
