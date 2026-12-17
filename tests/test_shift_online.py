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


def test_effective_sample_size():
    assert effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert effective_sample_size(np.r_[np.ones(49), 1000.0]) < 1.2


def test_adaptive_update_rule_by_hand():
    scores = np.r_[np.linspace(0.01, 1.0, 100), 5.0, 0.5, 0.5]
    q, miss, level = online.adaptive_conformal(scores, alpha=0.1, gamma=0.05, window=100, warmup=100)
    assert miss.tolist() == [True, False, False]
    assert level[0] == pytest.approx(0.1) and level[1] == pytest.approx(0.1 + 0.05 * (0.1 - 1)) and level[2] == pytest.approx(level[1] + 0.05 * 0.1)
    assert q[1] > q[0]                                   # after a miss the threshold goes up


def test_long_run_miss_rate_converges_whatever_the_stream_does():
    rng = np.random.default_rng(4)
    for kind in ("ramp", "jump", "stable"):
        scores, _ = data.drifting_scores(6000, rng, kind)
        _, miss, _ = online.adaptive_conformal(scores, 0.1, gamma=0.01)
        assert miss.mean() == pytest.approx(0.1, abs=0.01)
    adversarial = np.arange(6000.0)                      # every score larger than all before it
    _, miss, _ = online.adaptive_conformal(adversarial, 0.1, gamma=0.01)
    assert miss.mean() == pytest.approx(0.1, abs=0.01)


def test_without_adaptation_drift_costs_coverage():
    rng = np.random.default_rng(5)
    scores, _ = data.drifting_scores(6000, rng, "ramp")
    _, fixed = online.fixed_calibration(scores, 0.1, warmup=500)
    _, rolling, _ = online.adaptive_conformal(scores, 0.1, gamma=0.0, window=500, warmup=500)
    assert fixed.mean() > 0.3 and 0.1 < rolling.mean() < fixed.mean()


def test_on_a_stable_stream_everything_is_calibrated():
    rng = np.random.default_rng(6)
    scores, _ = data.drifting_scores(20_000, rng, "stable")
    _, fixed = online.fixed_calibration(scores, 0.1, warmup=2000)
    assert fixed.mean() == pytest.approx(0.1, abs=0.02)


def test_drift_generators():
    rng = np.random.default_rng(7)
    for kind, last in (("ramp", 3.0), ("jump", 1.0), ("stable", 1.0)):
        s, scale = data.drifting_scores(3000, rng, kind)
        assert (s >= 0).all() and scale[0] == pytest.approx(1.0) and scale[-1] == pytest.approx(last, abs=0.01)
    X, y = data.noisy_digits(rng)
    assert X.shape == (1797, 64) and set(y) == set(range(10))
