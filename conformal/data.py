"""Synthetic problems with known structure, for checking the methods."""
import numpy as np


def heteroscedastic(n: int, rng, shift: float = 0.0, dim: int = 3):
    """y = sin(2 x0) + 0.5 x1 + noise, where the noise grows with |x0|.
    `shift` moves the mean of x0, pushing inputs toward the noisy region."""
    X = rng.standard_normal((n, dim))
    X[:, 0] += shift
    y = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] + noise_sd(X) * rng.standard_normal(n)
    return X, y


def noise_sd(X):
    return 0.2 + 0.6 * np.abs(X[:, 0])


def shift_ratio(X, shift: float):
    """Density of x under the shifted distribution divided by the original: exp(shift x0 - shift^2 / 2)."""
    return np.exp(shift * X[:, 0] - 0.5 * shift * shift)


def drifting_scores(n: int, rng, kind: str = "ramp"):
    """A stream of absolute errors whose scale changes over time.
    ramp: grows steadily to three times its start. jump: doubles at one third
    and returns at two thirds. stable: no change."""
    t = np.arange(n) / n
    scale = {"ramp": 1.0 + 2.0 * t, "jump": np.where((t > 1 / 3) & (t < 2 / 3), 2.0, 1.0), "stable": np.ones(n)}[kind]
    return np.abs(rng.standard_normal(n)) * scale, scale


def noisy_digits(rng, noise: float = 6.0):
    """The scikit-learn digits with pixel noise added, so that a classifier is
    unsure often enough for prediction sets to matter."""
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    return X + noise * rng.standard_normal(X.shape), y
