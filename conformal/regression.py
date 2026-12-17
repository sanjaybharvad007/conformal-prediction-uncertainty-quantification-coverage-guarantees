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
