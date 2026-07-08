from torchriver import RiverProject

architectures = ["mlp", "cnn", "lstm", "gru", "cnn_lstm", "river_cnn_lstm", "transformer"]
results = []
for arch in architectures:
    project = RiverProject()
    project.make_synthetic(days=500, station_codes=["R001", "R002", "R003"])
    project.clean().use_model(arch, horizons=[14], lookback=30, hidden_dim=16)
    try:
        project.train(epochs=1, batch_size=128, verbose=False, min_windows=3)
        results.append({"architecture": arch, **project.metrics[14]})
    except Exception as exc:
        results.append({"architecture": arch, "error": str(exc)})

for row in results:
    print(row)
