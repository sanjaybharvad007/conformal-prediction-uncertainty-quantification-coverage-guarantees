"""Synthetic problems with known structure, for checking the methods."""
import numpy as np


def heteroscedastic(n: int, rng, shift: float = 0.0, dim: int = 3):
    """y = sin(2 x0) + 0.5 x1 + noise, where the noise grows with |x0|.
    `shift` moves the mean of x0, pushing inputs toward the noisy region."""
    X = rng.standard_normal((n, dim))
    X[:, 0] += shift
    y = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] + noise_sd(X) * rng.standard_normal(n)
    return X, y
