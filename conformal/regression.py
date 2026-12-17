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

    def interval(self, X):
        pred, half = self.model.predict(X), self.q * self.spread(X)
        return pred - half, pred + half


class ConformalizedQuantileRegression:
    """CQR (Romano, Patterson, Candes, 2019). Two models predict a low and a high
    quantile; calibration widens or narrows the band by one number so that the
    coverage is right. Intervals adapt in width and need not be symmetric."""

    def __init__(self, low_model, high_model, alpha: float = 0.1):
        self.low_model, self.high_model, self.alpha = low_model, high_model, alpha

    def fit(self, X, y):
        self.low_model.fit(X, y)
        self.high_model.fit(X, y)
        return self

    def calibrate(self, X, y):
        low, high = self.low_model.predict(X), self.high_model.predict(X)
        self.q = conformal_quantile(np.maximum(low - y, y - high), self.alpha)
        return self

    def interval(self, X):
        return self.low_model.predict(X) - self.q, self.high_model.predict(X) + self.q


class CVPlus:
    """CV+ and jackknife+ (Barber, Candes, Ramdas, Tibshirani, 2021): no separate
    calibration set. Each point's error is measured by a model that did not
    train on it, and the interval combines the fold models' predictions with
    those errors. folds = len(X) gives jackknife+. Guaranteed coverage is
    1 - 2 alpha; in practice it is close to 1 - alpha."""

    def __init__(self, make_model, folds: int = 10, alpha: float = 0.1, seed: int = 0):
        self.make_model, self.folds, self.alpha, self.seed = make_model, folds, alpha, seed

    def fit(self, X, y):
        n = len(X)
        folds = min(self.folds, n)
        self.fold_of = np.random.default_rng(self.seed).permutation(n) % folds
        self.models, self.residuals = [], np.empty(n)
        for k in range(folds):
            held = self.fold_of == k
            model = self.make_model().fit(X[~held], y[~held])
            self.residuals[held] = np.abs(y[held] - model.predict(X[held]))
            self.models.append(model)
        return self

    def interval(self, X):
        n = len(self.residuals)
        preds = np.stack([m.predict(X) for m in self.models])[self.fold_of]          # (n, test): the model that left point i out
        lower_all = np.sort(preds - self.residuals[:, None], axis=0)
        upper_all = np.sort(preds + self.residuals[:, None], axis=0)
        k_low = int(np.floor(self.alpha * (n + 1)))                                   # k-th smallest of the lower ends
        k_high = int(np.ceil((1 - self.alpha) * (n + 1)))                             # k-th smallest of the upper ends
        lower = lower_all[k_low - 1] if k_low >= 1 else np.full(X.shape[0], -np.inf)
        upper = upper_all[k_high - 1] if k_high <= n else np.full(X.shape[0], np.inf)
        return lower, upper
