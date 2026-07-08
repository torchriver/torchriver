from pathlib import Path
import pandas as pd
from torchriver import RiverProject

out = Path("torchriver_outputs")
out.mkdir(exist_ok=True)

project = RiverProject()
project.make_synthetic(days=800, station_codes=["R001", "R002", "R003", "R004"])
project.clean().use_model("river_cnn_lstm", horizons=[7, 14, 30], lookback=30)
project.train(epochs=2, batch_size=256, verbose=False)

project.df.to_csv(out / "cleaned_river_data.csv", index=False)
project.predict_all(14).to_csv(out / "predictions_14d.csv", index=False)
pd.DataFrame(project.metrics).T.to_csv(out / "training_metrics.csv")
project.export_notebook_artifacts(out / "production_artifacts")
project.save_model(out / "river_model.triver")
print("Exported to", out)
