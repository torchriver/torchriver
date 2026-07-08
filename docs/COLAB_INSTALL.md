# Install TorchRiver in Google Colab

Use the PyPI package directly. No local package upload is required.

```python
%pip install -q torchriver
```

Then test the installation:

```python
import torchriver
print(torchriver.__version__)

from torchriver import RiverProject
project = RiverProject()
project.make_synthetic(days=120)
project.clean()
project.use_model("river_cnn_lstm", horizons=[7], lookback=14, hidden_dim=16)
project.train(epochs=1, batch_size=128, min_windows=3)
print(project.predict("R001", horizon=7))
```

## Recommended Colab notebooks

GitHub and Colab links:

```text
https://colab.research.google.com/github/torchriver/torchriver/blob/main/notebooks/TorchRiver_Quick_Start.ipynb
https://colab.research.google.com/github/torchriver/torchriver/blob/main/notebooks/TorchRiver_Quick_Start_small.ipynb
https://colab.research.google.com/github/torchriver/torchriver/blob/main/notebooks/03_kaggle_url_train_river.ipynb
https://colab.research.google.com/github/torchriver/torchriver/blob/main/notebooks/09_gradio_rtl_arabic.ipynb
```

## TestPyPI installation for release testing

If you publish a release candidate to TestPyPI, install it in Colab with:

```python
%pip install -q --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchriver
```

For normal users, always use:

```python
%pip install -q torchriver
```
