"""Prediction intervals for regression.

Every class wraps models with fit(X, y) and predict(X) (scikit-learn style)
and offers calibrate(X_cal, y_cal) and interval(X) -> (lower, upper).
"""
import numpy as np

from .quantile import conformal_quantile


class SplitConformal:
    """The basic method: the interval is the prediction plus or minus one number,
    the calibrated quantile of the absolute errors. Same width everywhere."""

    def __init__(self, model, alpha: float = 0.1):
        self.model, self.alpha = model, alpha

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def scores(self, X, y):
        return np.abs(y - self.model.predict(X))

    def calibrate(self, X, y):
        self.q = conformal_quantile(self.scores(X, y), self.alpha)
        return self

    def interval(self, X):
        pred = self.model.predict(X)
        return pred - self.q, pred + self.q


class NormalizedConformal:
    """Errors are divided by an estimate of how hard each point is, so the
    interval is wider where the model expects to be wrong. The difficulty model
    is fitted to the absolute errors of the main model on held-back training data."""

    def __init__(self, model, spread_model, alpha: float = 0.1, floor: float = 1e-3, seed: int = 0):
        self.model, self.spread_model, self.alpha, self.floor, self.seed = model, spread_model, alpha, floor, seed

    def fit(self, X, y):
        idx = np.random.default_rng(self.seed).permutation(len(X))
        a, b = idx[: len(X) // 2], idx[len(X) // 2:]
        self.model.fit(X[a], y[a])
        self.spread_model.fit(X[b], np.abs(y[b] - self.model.predict(X[b])))
        return self

    def spread(self, X):
        return np.maximum(self.spread_model.predict(X), self.floor)

    def calibrate(self, X, y):
        self.q = conformal_quantile(np.abs(y - self.model.predict(X)) / self.spread(X), self.alpha)
        return self
