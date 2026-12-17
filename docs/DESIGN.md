# Design

## Models are passed in

Every regression class takes objects with `fit(X, y)` and `predict(X)`. The classification class takes predicted probabilities directly, so it works with any classifier, including one that is not available as an object.

## Fit, calibrate, predict

`fit` trains the underlying model(s) on training data. `calibrate` computes scores on separate data and stores one number (or one per class). `interval` or `predict_sets` applies it. Keeping `calibrate` separate makes it impossible to calibrate on the training data by accident, and lets one fitted model be calibrated many times, which the experiments rely on.
