# Architectures

Supported names:

- `river_cnn_lstm` - official notebook-derived architecture.
- `mlp`
- `cnn`
- `lstm`
- `gru`
- `cnn_lstm`
- `transformer`
- `custom`
- `elbe_cnn_lstm` - legacy alias only for old saved projects; new code should use `river_cnn_lstm`.

All built-in architectures accept input shaped `(batch, lookback, features)`.

`legacy_sigmoid=True` reproduces the original notebook's Sigmoid + BCELoss behavior. `legacy_sigmoid=False` uses BCEWithLogitsLoss and applies sigmoid only at prediction time, which is the default production setting.
