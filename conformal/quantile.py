"""The one statistical fact everything else rests on.

If n calibration scores and one test score are exchangeable (their joint
distribution does not depend on their order), the test score is equally likely
to be the smallest, second smallest, ..., largest of the n + 1. So it is at
most the k-th smallest calibration score with probability at least k / (n + 1).
Choosing k = ceil((n + 1)(1 - alpha)) gives coverage of at least 1 - alpha.
"""
import math

import numpy as np


def rank_needed(n: int, alpha: float) -> int:
    return math.ceil((n + 1) * (1 - alpha))


def conformal_quantile(scores, alpha: float) -> float:
    """The threshold on the score. Infinite when there are too few calibration
    points to promise the requested coverage."""
    scores = np.asarray(scores, dtype=np.float64)
    k = rank_needed(len(scores), alpha)
    if k > len(scores):
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


def expected_coverage(n: int, alpha: float) -> float:
    """Exact average coverage of split conformal with continuous scores."""
    return min(rank_needed(n, alpha), n + 1) / (n + 1)


def coverage_beta(n: int, alpha: float):
    """For one fixed calibration set of size n, the coverage over future test
    points is random: Beta(k, n + 1 - k). Returns (k, n + 1 - k)."""
    k = rank_needed(n, alpha)
    return k, n + 1 - k


def weighted_quantile(scores, weights, test_weights, alpha: float) -> np.ndarray:
    """Thresholds for weighted conformal prediction, one per test point.

    Calibration point i carries weight w_i and the test point its own weight;
    the threshold is the smallest score at which the normalised calibration
    weight reaches 1 - alpha. With all weights equal this is conformal_quantile.
    """
    scores, weights = np.asarray(scores, np.float64), np.asarray(weights, np.float64)
    test_weights = np.atleast_1d(np.asarray(test_weights, np.float64))
    order = np.argsort(scores)
    cum = np.cumsum(weights[order])
    need = (1 - alpha) * (cum[-1] + test_weights)
    idx = np.searchsorted(cum, need * (1 - 1e-12), side="left")
    out = np.full(len(test_weights), np.inf)
    ok = idx < len(scores)
    out[ok] = scores[order][idx[ok]]
    return out
