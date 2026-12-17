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


@pytest.mark.parametrize("model", [Constant, LinearRegression])
def test_coverage_holds_however_bad_the_model(model):
    rng = np.random.default_rng(1)
    cov, width = [], []
    for _ in range(60):
        (xa, ya), (xc, yc), (xt, yt) = split(rng, (200, 200, 1500))
        lo, hi = SplitConformal(model(), 0.1).fit(xa, ya).calibrate(xc, yc).interval(xt)
        cov.append(metrics.coverage(lo, hi, yt))
        width.append(metrics.mean_width(lo, hi))
    assert np.mean(cov) == pytest.approx(0.9, abs=0.012)


def test_a_better_model_gives_narrower_intervals_not_more_coverage():
    rng = np.random.default_rng(2)
    (xa, ya), (xc, yc), (xt, yt) = split(rng, (3000, 2000, 5000))
    out = {}
    for name, model in (("constant", Constant()), ("boosting", GradientBoostingRegressor(random_state=0))):
        lo, hi = SplitConformal(model, 0.1).fit(xa, ya).calibrate(xc, yc).interval(xt)
        out[name] = (metrics.coverage(lo, hi, yt), metrics.mean_width(lo, hi))
    assert abs(out["constant"][0] - out["boosting"][0]) < 0.03
    assert out["boosting"][1] < 0.9 * out["constant"][1]
