"""When test inputs come from a different distribution than calibration inputs.

Plain conformal prediction then loses its guarantee. If the relationship
between x and y is unchanged (covariate shift), weighting each calibration
point by how much more likely its x is under the test distribution restores
it (Tibshirani, Barber, Candes, Ramdas, 2019).
"""
import numpy as np

from .quantile import weighted_quantile


class WeightedSplitConformal:
    def __init__(self, model, weight_fn, alpha: float = 0.1):
        """weight_fn(X) -> density ratio test/calibration at each row, up to a constant."""
        self.model, self.weight_fn, self.alpha = model, weight_fn, alpha

    def calibrate(self, X, y):
        self.scores = np.abs(y - self.model.predict(X))
        self.weights = self.weight_fn(X)
        return self

    def interval(self, X):
        pred = self.model.predict(X)
        q = weighted_quantile(self.scores, self.weights, self.weight_fn(X), self.alpha)
        return pred - q, pred + q


def estimate_weights(X_calibration, X_test, classifier=None):
    """Learn the density ratio from the two samples of inputs alone: train a
    classifier to tell them apart; its odds are the ratio. Returns weight_fn."""
    from sklearn.linear_model import LogisticRegression
    clf = classifier or LogisticRegression(max_iter=1000)
    X = np.vstack([X_calibration, X_test])
    labels = np.r_[np.zeros(len(X_calibration)), np.ones(len(X_test))]
    clf.fit(X, labels)
    prior = len(X_calibration) / len(X_test)

    def weight_fn(A):
        p = np.clip(clf.predict_proba(A)[:, 1], 1e-6, 1 - 1e-6)
        return prior * p / (1 - p)
    return weight_fn


def effective_sample_size(weights) -> float:
    """How many equally weighted points the weighted sample is worth."""
    w = np.asarray(weights, np.float64)
    return float(w.sum() ** 2 / (w * w).sum())
