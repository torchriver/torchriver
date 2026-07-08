from torchriver import RiverProject

FILE_PATH = "my_river_data.csv"  # csv/xlsx/parquet/json/jsonl/feather/pkl

mapping = {
    "date": "date",
    "station": "station_id",
    "station_name": "station_name",
    "discharge": "discharge_m3s",
    # Optional if not present; TorchRiver computes Q10 and target automatically:
    # "target": "target_lowflow",
}

project = RiverProject(title="Custom River Data")
project.load_file(FILE_PATH, mapping=mapping)
project.clean()
project.use_model("river_cnn_lstm", horizons=[7, 14], lookback=30, balance_classes=True)
project.train(epochs=3, batch_size=256)
print(project.predict_all(14))
project.save_model("custom_file_model.triver")
