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
