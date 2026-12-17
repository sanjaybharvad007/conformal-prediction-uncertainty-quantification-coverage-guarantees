"""How good is a set of intervals or prediction sets?"""
import numpy as np


def coverage(lower, upper, y) -> float:
    return float(np.mean((y >= lower) & (y <= upper)))


def mean_width(lower, upper) -> float:
    return float(np.mean(upper - lower))


def coverage_by_group(lower, upper, y, groups) -> dict:
    """Coverage within each value of `groups`: the guarantee is on average only,
    so this is where methods differ."""
    inside = (y >= lower) & (y <= upper)
    return {g: float(inside[groups == g].mean()) for g in np.unique(groups)}


def set_coverage(sets, y) -> float:
    return float(np.mean(sets[np.arange(len(y)), y]))


def mean_set_size(sets) -> float:
    return float(sets.sum(axis=1).mean())


def coverage_by_class(sets, y) -> np.ndarray:
    hit = sets[np.arange(len(y)), y]
    return np.array([hit[y == k].mean() if (y == k).any() else np.nan for k in range(sets.shape[1])])


def coverage_by_set_size(sets, y) -> dict:
    """Coverage among samples whose set has a given size. Adaptive methods keep
    this near the target at every size; non-adaptive ones do not."""
    hit, size = sets[np.arange(len(y)), y], sets.sum(axis=1)
    return {int(s): float(hit[size == s].mean()) for s in np.unique(size)}
