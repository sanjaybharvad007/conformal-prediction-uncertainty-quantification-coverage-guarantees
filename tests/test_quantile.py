import numpy as np
import pytest
from scipy import stats

from conformal.quantile import conformal_quantile, coverage_beta, expected_coverage, rank_needed, weighted_quantile


def test_rank_and_quantile_on_a_hand_example():
    scores = [5, 1, 4, 2, 3, 9, 8, 7, 6]                    # n = 9
    assert rank_needed(9, 0.1) == 9 and conformal_quantile(scores, 0.1) == 9
    assert rank_needed(9, 0.2) == 8 and conformal_quantile(scores, 0.2) == 8
    assert conformal_quantile(scores, 0.5) == 5


def test_too_few_points_gives_an_infinite_threshold():
    assert conformal_quantile([1.0] * 8, 0.1) == float("inf")       # 9 * 0.9 = 8.1 -> needs the 9th of 8
    assert conformal_quantile([1.0] * 9, 0.1) == 1.0
    assert expected_coverage(8, 0.1) == 1.0


@pytest.mark.parametrize("n", [9, 19, 50, 137])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.3])
def test_average_coverage_is_exactly_the_formula(n, alpha):
    rng = np.random.default_rng(n)
    reps = 60_000
    cal, test = rng.standard_normal((reps, n)), rng.standard_normal(reps)
    k = rank_needed(n, alpha)
    q = np.sort(cal, axis=1)[:, k - 1] if k <= n else np.full(reps, np.inf)
    assert (test <= q).mean() == pytest.approx(expected_coverage(n, alpha), abs=0.006)
    assert expected_coverage(n, alpha) >= 1 - alpha


def test_coverage_given_one_calibration_set_follows_the_beta_law():
    rng = np.random.default_rng(0)
    n, alpha = 100, 0.1
    cal = rng.random((20_000, n))
    q = np.sort(cal, axis=1)[:, rank_needed(n, alpha) - 1]           # for uniform scores, coverage of a set = its threshold
    a, b = coverage_beta(n, alpha)
    assert q.mean() == pytest.approx(stats.beta(a, b).mean(), abs=0.001)
    assert q.std() == pytest.approx(stats.beta(a, b).std(), rel=0.03)


def test_the_guarantee_does_not_depend_on_the_distribution():
    rng = np.random.default_rng(1)
    for draw in (rng.standard_cauchy, lambda s: rng.exponential(size=s) ** 3, lambda s: rng.integers(0, 1000, s).astype(float) + rng.random(s)):
        cal, test = draw((40_000, 49)), draw(40_000)
        q = np.sort(cal, axis=1)[:, rank_needed(49, 0.1) - 1]
        assert (test <= q).mean() == pytest.approx(0.9, abs=0.006)


def test_equal_weights_reduce_to_the_ordinary_quantile():
    rng = np.random.default_rng(2)
    for n in (9, 20, 77):
        s = rng.random(n)
        for alpha in (0.1, 0.25):
            assert weighted_quantile(s, np.ones(n), 1.0, alpha)[0] == conformal_quantile(s, alpha)


def test_weights_move_the_threshold_toward_heavy_points():
    s = np.arange(1.0, 11.0)
    up = weighted_quantile(s, np.where(s > 5, 10.0, 1.0), 1.0, 0.3)[0]
    down = weighted_quantile(s, np.where(s > 5, 0.1, 1.0), 1.0, 0.3)[0]
    assert up > conformal_quantile(s, 0.3) > down


def test_a_heavy_test_point_can_make_the_threshold_infinite():
    out = weighted_quantile(np.arange(10.0), np.ones(10), np.array([0.5, 1.0, 50.0]), 0.1)
    assert np.isfinite(out[0]) and out[2] == np.inf
