import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from conformal import data, metrics
from conformal.regression import ConformalizedQuantileRegression, CVPlus, NormalizedConformal, SplitConformal


class Constant:
    def fit(self, X, y):
        self.mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean)


def split(rng, n=(600, 400, 4000)):
    return [data.heteroscedastic(k, rng) for k in n]


def test_split_conformal_interval_is_prediction_plus_minus_the_quantile():
    rng = np.random.default_rng(0)
    (xa, ya), (xc, yc), (xt, yt) = split(rng)
    m = SplitConformal(LinearRegression(), 0.1).fit(xa, ya).calibrate(xc, yc)
    lo, hi = m.interval(xt)
    np.testing.assert_allclose((lo + hi) / 2, m.model.predict(xt))
    np.testing.assert_allclose(hi - lo, 2 * m.q)
    assert m.q == np.sort(np.abs(yc - m.model.predict(xc)))[int(np.ceil(401 * 0.9)) - 1]
