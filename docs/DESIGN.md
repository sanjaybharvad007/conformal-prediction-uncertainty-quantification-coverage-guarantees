# Design

## Models are passed in

Every regression class takes objects with `fit(X, y)` and `predict(X)`. The classification class takes predicted probabilities directly, so it works with any classifier, including one that is not available as an object.

## Fit, calibrate, predict

`fit` trains the underlying model(s) on training data. `calibrate` computes scores on separate data and stores one number (or one per class). `interval` or `predict_sets` applies it. Keeping `calibrate` separate makes it impossible to calibrate on the training data by accident, and lets one fitted model be calibrated many times, which the experiments rely on.

## Normalised conformal

The training data are split in half: the main model is fitted on one half and the difficulty model on the absolute errors of the main model on the other half. Fitting both on the same data would teach the difficulty model the training errors, which are too small. Predicted difficulties are floored at 0.001.

## CV+ in arrays

Fold predictions for all test points are stacked into a matrix (folds × test points) and indexed by each training point's fold, giving (training points × test points). Adding and subtracting the residuals and sorting along the first axis gives all intervals at once.

## Classification scores for every label

`all_scores` returns the score each label would have *if it were the true one*, for every sample. Calibration reads off the true label's column; prediction compares every column with the threshold. One function serves both, so the two cannot disagree.

For APS the same random number `U` is used for all labels of a sample.
