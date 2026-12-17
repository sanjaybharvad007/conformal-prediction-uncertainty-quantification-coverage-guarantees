"""Data that arrive in order and drift. Exchangeability is gone, so the
ordinary guarantee is too. Adaptive conformal inference (Gibbs and Candes,
2021) treats the miscoverage level itself as something to steer: after a miss
it asks for wider intervals, after a hit slightly narrower ones. Whatever the
data do, the long-run miss rate converges to alpha."""
import numpy as np


def _level_quantile(history, level):
    """Empirical quantile of past scores at coverage `level`; infinite above 1, zero below 0."""
    if level >= 1.0 or len(history) == 0:
        return np.inf
    if level <= 0.0:
        return 0.0
    return float(np.quantile(history, level, method="higher"))
