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
