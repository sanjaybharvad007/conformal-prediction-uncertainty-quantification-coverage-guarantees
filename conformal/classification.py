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
