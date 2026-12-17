"""How good is a set of intervals or prediction sets?"""
import numpy as np


def coverage(lower, upper, y) -> float:
    return float(np.mean((y >= lower) & (y <= upper)))


def mean_width(lower, upper) -> float:
    return float(np.mean(upper - lower))
