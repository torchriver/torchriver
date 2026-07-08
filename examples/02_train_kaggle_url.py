import os
import getpass
from torchriver import RiverProject

DATA_SOURCE = "kaggle"
KAGGLE_URL = "https://www.kaggle.com/datasets/assemelqirsh/elbe-river-data-lake"
KAGGLE_USERNAME = "amrtweg"
ASK_KAGGLE_TOKEN = True
FALLBACK_SYNTHETIC = False
NROWS = 200_000

if DATA_SOURCE == "kaggle":
    os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
    if ASK_KAGGLE_TOKEN and not os.environ.get("KAGGLE_KEY"):
        os.environ["KAGGLE_KEY"] = getpass.getpass("Paste Kaggle API key/token hidden: ")

project = RiverProject(title="TorchRiver", lang="ar", direction="rtl")
project.load_kaggle(KAGGLE_URL, nrows=NROWS, fallback_synthetic=FALLBACK_SYNTHETIC)
print(project.mapping)
print(project.df.head())
print(project.show_summary())

project.clean()
project.use_model(
    name="river_cnn_lstm",  # official architecture
    horizons=[7, 14, 30],
    lookback=30,
    device="auto",
    window_mode="per_station",
    balance_classes=True,
)
project.train(epochs=2, batch_size=512, lr=0.001, verbose=True)
print(project.predict_all(horizon=14))
project.save_model("elbe_kaggle_model.triver")
