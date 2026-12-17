import numpy as np
import pytest

from conformal import metrics
from conformal.classification import ConformalClassifier, all_scores

P = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])


def test_lac_scores():
    np.testing.assert_allclose(all_scores(P, "lac"), 1 - P)


def test_aps_scores_without_randomisation_are_cumulative_mass():
    np.testing.assert_allclose(all_scores(P, "aps")[0], [0.5, 0.8, 1.0])
    assert all_scores(P, "aps")[1, 2] == pytest.approx(0.8) and all_scores(P, "aps")[1].max() == pytest.approx(1.0)


def test_aps_randomisation_removes_a_share_of_the_class_own_mass():
    s = all_scores(P, "aps", u=np.array([0.0, 0.5]))
    np.testing.assert_allclose(s[0], [0.0, 0.5, 0.8])           # u = 0: only the mass above
    assert s[1, 2] == pytest.approx(0.4)                        # top class, half of its own 0.8


def test_raps_adds_a_penalty_per_rank_beyond_the_first():
    np.testing.assert_allclose(all_scores(P, "raps", lam=0.1, k_reg=1)[0], [0.5, 0.9, 1.2])
    np.testing.assert_allclose(all_scores(P, "raps", lam=0.1, k_reg=2)[0], [0.5, 0.8, 1.1])


def test_sets_follow_from_the_threshold():
    c = ConformalClassifier("lac", randomized=False)
    c.q = np.full(3, 0.75)
    assert c.predict_sets(P).tolist() == [[True, True, False], [False, False, True]]
    c = ConformalClassifier("aps", randomized=False)
    c.q = np.full(3, 0.85)
    assert c.predict_sets(P).tolist() == [[True, True, False], [False, False, True]]


def simulate(rng, n, classes=6, sharp=2.0):
    """A classifier whose probabilities are exactly right: labels are drawn from them."""
    logits = sharp * rng.standard_normal((n, classes)) * rng.uniform(0.2, 1.5, (n, 1))
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = (rng.random((n, 1)) > np.cumsum(p, axis=1)).sum(axis=1)
    return p, np.minimum(y, classes - 1)


@pytest.mark.parametrize("method,randomized", [("lac", False), ("aps", True), ("raps", True)])
def test_coverage_is_at_the_target(method, randomized):
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(150):
        p, y = simulate(rng, 2300)
        c = ConformalClassifier(method, 0.1, randomized).calibrate(p[:300], y[:300], rng)
        cov.append(metrics.set_coverage(c.predict_sets(p[300:], rng), y[300:]))
    assert np.mean(cov) == pytest.approx(0.9, abs=0.008)


def test_randomisation_keeps_the_coverage_and_shrinks_the_sets():
    rng = np.random.default_rng(1)
    p, y = simulate(rng, 30_000)
    plain = ConformalClassifier("aps", 0.1, randomized=False).calibrate(p[:5000], y[:5000])
    random = ConformalClassifier("aps", 0.1, randomized=True).calibrate(p[:5000], y[:5000], rng)
    a, b = plain.predict_sets(p[5000:]), random.predict_sets(p[5000:], rng)
    assert metrics.set_coverage(a, y[5000:]) == pytest.approx(0.9, abs=0.015) and metrics.set_coverage(b, y[5000:]) == pytest.approx(0.9, abs=0.015)
    assert metrics.mean_set_size(b) < metrics.mean_set_size(a) - 0.2


def test_including_the_top_label_removes_empty_sets_and_cannot_lower_coverage():
    rng = np.random.default_rng(4)
    p, y = simulate(rng, 30_000)
    bare = ConformalClassifier("aps", 0.1, randomized=False).calibrate(p[:5000], y[:5000])
    full = ConformalClassifier("aps", 0.1, randomized=False, include_top=True).calibrate(p[:5000], y[:5000])
    a, b = bare.predict_sets(p[5000:]), full.predict_sets(p[5000:])
    assert (a.sum(1) == 0).mean() > 0.01 and (b.sum(1) == 0).sum() == 0
    assert (b | a == b).all() and metrics.set_coverage(b, y[5000:]) > metrics.set_coverage(a, y[5000:])


def test_lac_gives_the_smallest_sets_and_aps_the_most_even_coverage():
    rng = np.random.default_rng(2)
    p, y = simulate(rng, 60_000)
    out = {}
    for method in ("lac", "aps"):
        c = ConformalClassifier(method, 0.1, method != "lac").calibrate(p[:10_000], y[:10_000], rng)
        sets = c.predict_sets(p[10_000:], rng)
        confident = p[10_000:].max(axis=1) > 0.9
        hit = sets[np.arange(50_000), y[10_000:]]
        out[method] = (metrics.mean_set_size(sets), hit[confident].mean(), hit[~confident].mean())
    assert out["lac"][0] < out["aps"][0]
    assert abs(out["aps"][1] - out["aps"][2]) < 0.03                 # same coverage on easy and hard samples
    assert out["lac"][1] - out["lac"][2] > 0.04                      # lac over-covers the easy ones, under-covers the hard


def test_per_class_calibration_fixes_a_neglected_class():
    rng = np.random.default_rng(3)
    p, y = simulate(rng, 40_000, classes=4)
    p[:, 3] *= 0.25                                                  # the model under-rates class 3
    p /= p.sum(1, keepdims=True)
    plain = ConformalClassifier("lac", 0.1, False).calibrate(p[:10_000], y[:10_000])
    fair = ConformalClassifier("lac", 0.1, False, per_class=True).calibrate(p[:10_000], y[:10_000])
    by_plain = metrics.coverage_by_class(plain.predict_sets(p[10_000:]), y[10_000:])
    by_fair = metrics.coverage_by_class(fair.predict_sets(p[10_000:]), y[10_000:])
    assert by_plain[3] < 0.8 and by_fair.min() > 0.87 and len(set(fair.q)) == 4


def test_set_metrics():
    sets = np.array([[True, False, False], [True, True, False], [False, True, True], [True, True, True]])
    y = np.array([0, 2, 2, 1])
    assert metrics.set_coverage(sets, y) == 0.75 and metrics.mean_set_size(sets) == 2.0
    assert metrics.coverage_by_set_size(sets, y) == {1: 1.0, 2: 0.5, 3: 1.0}
    by = metrics.coverage_by_class(sets, y)
    assert by[0] == 1.0 and by[1] == 1.0 and by[2] == 0.5


def test_errors():
    with pytest.raises(ValueError):
        all_scores(P, "magic")
    with pytest.raises(ValueError):
        ConformalClassifier("aps").calibrate(P, np.array([0, 2]))
