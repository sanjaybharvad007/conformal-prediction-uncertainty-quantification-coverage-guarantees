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
