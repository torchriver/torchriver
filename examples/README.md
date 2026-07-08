# TorchRiver examples

Install TorchRiver from PyPI, then run any example from the project root.

```bash
pip install torchriver
python examples/01_train_synthetic.py
```

Main examples:

- `01_train_synthetic.py`: quick training without external data.
- `02_train_kaggle_url.py`: Elbe Kaggle URL training with hidden API token prompt.
- `03_kaggle_or_default_switch.py`: choose Kaggle or fallback synthetic.
- `04_train_custom_file.py`: CSV/Excel/Parquet/JSON local files.
- `05_train_url_data.py`: direct data URL.
- `06_save_load_predict.py`: `.triver` save/load.
- `07_compare_architectures.py`: compare supported model architectures.
- `08_gradio_app.py`: Arabic RTL Gradio app.
- `09_batch_predictions_export.py`: batch predictions and artifact export.
- `10_custom_schema_any_river.py`: custom column mapping.
