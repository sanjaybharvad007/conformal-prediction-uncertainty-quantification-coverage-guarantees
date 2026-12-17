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


def adaptive_conformal(scores, alpha: float = 0.1, gamma: float = 0.005, window: int = 500, warmup: int = 100):
    """Run through a stream of scores. At each step, set a threshold from the
    previous `window` scores, see whether the new score exceeds it, and update.

    Returns (thresholds, miss flags, alpha_t), each of length len(scores) - warmup.
    gamma = 0 is a rolling-window split conformal with no adaptation.
    """
    scores = np.asarray(scores, np.float64)
    a = alpha
    thresholds, misses, levels = [], [], []
    for t in range(warmup, len(scores)):
        q = _level_quantile(scores[max(0, t - window):t], 1.0 - a)
        miss = scores[t] > q
        thresholds.append(q)
        misses.append(miss)
        levels.append(a)
        a = a + gamma * (alpha - miss)
    return np.array(thresholds), np.array(misses), np.array(levels)


def fixed_calibration(scores, alpha: float = 0.1, warmup: int = 100):
    """Calibrate once on the first `warmup` scores and never again."""
    scores = np.asarray(scores, np.float64)
    k = int(np.ceil((warmup + 1) * (1 - alpha)))
    q = np.sort(scores[:warmup])[min(k, warmup) - 1]
    return np.full(len(scores) - warmup, q), scores[warmup:] > q
