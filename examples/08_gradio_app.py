from torchriver import RiverProject

project = RiverProject(title="TorchRiver", lang="ar", direction="rtl")
project.make_synthetic(days=700, station_codes=["R001", "R002", "R003"])
project.clean().use_model("river_cnn_lstm", horizons=[14], lookback=30)
project.train(epochs=1, batch_size=128, verbose=False)

project.launch_river_style(
    title="TorchRiver",
    lang="ar",
    direction="rtl",
    share=True,
)
