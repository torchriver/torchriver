from torchriver import RiverProject

DATA_URL = "https://example.com/river_data.csv"  # direct csv/parquet/json/xlsx or zip containing one
project = RiverProject(title="URL Data Training")
project.load_url(DATA_URL, nrows=100_000)
project.clean()
project.use_model("river_cnn_lstm", horizons=[14], lookback=30)
project.train(epochs=2, batch_size=256)
print(project.predict_all(14))
