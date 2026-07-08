import os
import getpass
from torchriver import RiverProject

USE_KAGGLE = True
FALLBACK_TO_DEFAULT_DATA = True
KAGGLE_URL = "https://www.kaggle.com/datasets/assemelqirsh/elbe-river-data-lake"
KAGGLE_USERNAME = "amrtweg"
ASK_KAGGLE_TOKEN = True
NROWS = 200_000

project = RiverProject(title="TorchRiver Kaggle or Default")

if USE_KAGGLE:
    os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
    if ASK_KAGGLE_TOKEN and not os.environ.get("KAGGLE_KEY"):
        os.environ["KAGGLE_KEY"] = getpass.getpass("Paste Kaggle API key/token hidden: ")
    project.load_kaggle(KAGGLE_URL, nrows=NROWS, fallback_synthetic=FALLBACK_TO_DEFAULT_DATA)
else:
    project.make_synthetic(days=800, station_codes=["R001", "R002", "R003"])

project.clean().use_model("river_cnn_lstm", horizons=[14], lookback=30)
project.train(epochs=2, batch_size=512, verbose=True)
print(project.predict_all(14))
