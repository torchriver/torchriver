# Custom data

Use `load_file`, `load_folder`, `load_url`, or `load_kaggle`.

```python
project.load_file(
    "river.csv",
    mapping={
        "date": "day",
        "station": "gauge_id",
        "station_name": "gauge_name",
        "discharge": "Q_m3s",
        "low_flow_threshold": "Q10",
        "target": "low_flow_flag",
    },
)
```

Supported files: CSV, Excel, Parquet, JSON, JSONL, Feather, and Pickle. Folder loading recursively searches for the most likely data file.

If there is no threshold column, TorchRiver computes Q10 per station. If there is no target column, TorchRiver creates `target_lowflow` from discharge and threshold.
