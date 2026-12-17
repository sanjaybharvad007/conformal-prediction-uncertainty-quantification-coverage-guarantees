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
