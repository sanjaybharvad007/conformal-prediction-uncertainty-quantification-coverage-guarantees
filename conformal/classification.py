"""Prediction sets for classification: instead of one label, a set of labels
that contains the true one with the requested probability."""
import numpy as np

from .quantile import conformal_quantile


def all_scores(proba, method: str = "aps", u=None, lam: float = 0.0, k_reg: int = 1) -> np.ndarray:
    """Score of every class for every sample, shape (n, classes): how surprising
    it would be if that class were the true one.

    lac:  1 - p(class). Smallest sets on average; ignores how uncertain the sample is.
    aps:  probability mass of all classes ranked above this one, plus a random
          part of its own (Romano, Sesia, Candes, 2020). Adapts set size to difficulty.
    raps: aps plus a penalty lam for every rank beyond k_reg, which stops long
          tails of unlikely classes (Angelopoulos et al., 2021).
    """
    proba = np.asarray(proba, dtype=np.float64)
    if method == "lac":
        return 1.0 - proba
    if method not in ("aps", "raps"):
        raise ValueError(f"unknown method {method!r}")
    order = np.argsort(-proba, axis=1)
    sorted_p = np.take_along_axis(proba, order, axis=1)
    above = np.cumsum(sorted_p, axis=1) - sorted_p                  # mass strictly above each rank
    u = np.ones((len(proba), 1)) if u is None else np.asarray(u).reshape(-1, 1)
    sorted_scores = above + u * sorted_p
    if method == "raps":
        sorted_scores = sorted_scores + lam * np.maximum(np.arange(1, proba.shape[1] + 1) - k_reg, 0)
    scores = np.empty_like(sorted_scores)
    np.put_along_axis(scores, order, sorted_scores, axis=1)
    return scores


class ConformalClassifier:
    """Calibrate on predicted probabilities and true labels; then turn new
    probabilities into label sets.

    randomized: in aps/raps, count only a random share of each class's own
        probability. Coverage is the same either way; the sets are much smaller
        with it. Needs an rng at calibration and prediction.
    per_class:  calibrate a separate threshold for each class (Mondrian), so
        that coverage holds for every class and not only on average.
    include_top: always put the most likely label in the set. Without it a set
        can be empty, which is a valid answer ("nothing looks plausible") that
        many applications cannot use. Coverage can only go up.
    """

    def __init__(self, method: str = "aps", alpha: float = 0.1, randomized: bool = True, per_class: bool = False, lam: float = 0.01, k_reg: int = 1,
                 include_top: bool = False):
        self.method, self.alpha, self.randomized, self.per_class, self.lam, self.k_reg = method, alpha, randomized, per_class, lam, k_reg
        self.include_top = include_top

    def _scores(self, proba, rng):
        u = None
        if self.randomized and self.method != "lac":
            if rng is None:
                raise ValueError("randomized sets need an rng")
            u = rng.random(len(proba))
        return all_scores(proba, self.method, u, self.lam, self.k_reg)

    def calibrate(self, proba, y, rng=None):
        y = np.asarray(y)
        true_scores = self._scores(proba, rng)[np.arange(len(y)), y]
        n_classes = np.asarray(proba).shape[1]
        if self.per_class:
            self.q = np.array([conformal_quantile(true_scores[y == k], self.alpha) for k in range(n_classes)])
        else:
            self.q = np.full(n_classes, conformal_quantile(true_scores, self.alpha))
        return self

    def predict_sets(self, proba, rng=None) -> np.ndarray:
        """Boolean matrix (n, classes): which labels are in each set."""
        sets = self._scores(proba, rng) <= self.q
        if self.include_top:
            sets[np.arange(len(sets)), np.argmax(proba, axis=1)] = True
        return sets
