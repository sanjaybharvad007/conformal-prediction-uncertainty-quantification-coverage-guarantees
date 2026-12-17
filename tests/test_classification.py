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
