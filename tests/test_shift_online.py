import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from conformal import data, metrics, online
from conformal.regression import SplitConformal
from conformal.shift import WeightedSplitConformal, effective_sample_size, estimate_weights

SHIFT = 1.5


def one_run(rng, weight="true"):
    xa, ya = data.heteroscedastic(1000, rng)
    xc, yc = data.heteroscedastic(1500, rng)
    xt, yt = data.heteroscedastic(3000, rng, shift=SHIFT)
    model = LinearRegression().fit(xa, ya)
    plain = SplitConformal(model, 0.1).calibrate(xc, yc)
    fn = (lambda A: data.shift_ratio(A, SHIFT)) if weight == "true" else estimate_weights(xc, xt)
    weighted = WeightedSplitConformal(model, fn, 0.1).calibrate(xc, yc)
    return metrics.coverage(*plain.interval(xt), yt), metrics.coverage(*weighted.interval(xt), yt)


def test_shift_breaks_plain_conformal_and_true_weights_repair_it():
    rng = np.random.default_rng(0)
    runs = np.array([one_run(rng) for _ in range(40)])
    assert runs[:, 0].mean() < 0.84
    assert runs[:, 1].mean() == pytest.approx(0.9, abs=0.02)


def test_estimated_weights_repair_most_of_it():
    rng = np.random.default_rng(1)
    runs = np.array([one_run(rng, "estimated") for _ in range(25)])
    assert runs[:, 1].mean() > runs[:, 0].mean() + 0.04 and runs[:, 1].mean() > 0.87


def test_the_shift_ratio_is_a_density_ratio():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((400_000, 3))
    w = data.shift_ratio(x, SHIFT)
    assert w.mean() == pytest.approx(1.0, abs=0.02)
    assert (w * x[:, 0]).mean() == pytest.approx(SHIFT, abs=0.03)       # reweighting recovers the shifted mean


def test_estimated_weights_track_the_true_ratio():
    rng = np.random.default_rng(3)
    a, _ = data.heteroscedastic(20_000, rng)
    b, _ = data.heteroscedastic(20_000, rng, shift=SHIFT)
    est, true = estimate_weights(a, b)(a), data.shift_ratio(a, SHIFT)
    assert np.corrcoef(np.log(est), np.log(true))[0, 1] > 0.99
