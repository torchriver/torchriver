# Troubleshooting

## Loss is NaN

TorchRiver validates data before training and stops if features are all NaN, all constant, labels are invalid, or windows are insufficient. Try:

- Verify discharge and target columns.
- Use `legacy_sigmoid=False`.
- Lower `lr`.
- Check feature NaN/Inf values.
- Increase data rows.

## Predictions are constant, such as 0.9999 for all stations

Run:

```python
project.diagnose_predictions(horizon=14)
```

Try:

- `balance_classes=True`
- Check `target_lowflow` distribution.
- Check feature variance.
- Use `window_mode="per_station"`.
- Increase epochs or reduce learning rate.
- Use `legacy_sigmoid=False`.

## Missing `discharge_m3s`

Provide mapping:

```python
mapping={"discharge": "Q_m3s"}
```

## Kaggle credentials

Do not hardcode keys. Use `KAGGLE_USERNAME` and `KAGGLE_KEY`, `~/.kaggle/kaggle.json`, or opendatasets' prompt.
