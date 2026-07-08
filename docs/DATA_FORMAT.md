# Data format

TorchRiver expects one row per station/date observation.

Default internal columns:

- `date`: daily or timestamp-like date.
- `station_code`: station, gauge, site, or river identifier.
- `station`: station or river display name.
- `discharge_m3s`: discharge / flow / streamflow value.
- `low_flow_q10_threshold_m3s`: low-flow threshold. If missing, Q10 is calculated per station.
- `target_lowflow`: binary target. If missing, it is calculated from discharge and threshold.
- Optional numeric features: `sdi_30`, `precipitation_mm`, `temperature_c`, `ndwi`, and any other numeric columns.

Text columns are not used for training. Numeric feature selection follows the original notebook by excluding `date`, `station_code`, `station`, `station_original`, `river`, and `target_lowflow`, then keeping numeric columns.
