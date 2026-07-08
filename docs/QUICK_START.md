# Quick start

Install TorchRiver from PyPI:

```bash
pip install torchriver
```

In Colab:

```python
%pip install -q torchriver
```

Train and predict with synthetic data:

```python
from torchriver import RiverProject

project = RiverProject(title="River Warning")
project.make_synthetic(days=180)
project.clean()
project.use_model("river_cnn_lstm", horizons=[7], lookback=30)
project.train(epochs=1, batch_size=64)
print(project.predict_all(horizon=7))
```

Recommended notebooks:

```text
notebooks/TorchRiver_Quick_Start.ipynb
notebooks/TorchRiver_Quick_Start_small.ipynb
```

Open the main notebook in Colab:

```text
https://colab.research.google.com/github/torchriver/torchriver/blob/main/notebooks/TorchRiver_Quick_Start.ipynb
notebooks/TorchRiver_Quick_Start_small.ipynb
```
