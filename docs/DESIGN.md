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

## Weighted quantile for many test points

Calibration scores are sorted once and their weights accumulated. For each test point, the required mass `(1 − α)(Σw + w_test)` is located in the cumulative weights by binary search.

## Online procedure

`adaptive_conformal` walks the stream once. The quantile at each step is taken from a window of the most recent scores. A level of 1 or more returns `+∞`; a level of 0 or less returns 0.

## Experiments

One random generator is threaded through all experiments in a fixed order, so the whole run is reproducible from a single seed. Where many calibration sets are needed (§5.1) a pool of 200,000 scores from one fitted model is resampled, which is exchangeable sampling and far cheaper than refitting.
