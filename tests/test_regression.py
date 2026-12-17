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


def test_normalized_intervals_are_wider_where_the_noise_is_larger():
    rng = np.random.default_rng(3)
    (xa, ya), (xc, yc), (xt, yt) = split(rng, (4000, 1000, 5000))
    m = NormalizedConformal(GradientBoostingRegressor(random_state=0), GradientBoostingRegressor(random_state=1), 0.1).fit(xa, ya).calibrate(xc, yc)
    lo, hi = m.interval(xt)
    easy, hard = np.abs(xt[:, 0]) < 0.5, np.abs(xt[:, 0]) > 1.5
    assert (hi - lo)[hard].mean() > 1.8 * (hi - lo)[easy].mean()
    assert metrics.coverage(lo, hi, yt) == pytest.approx(0.9, abs=0.03)
    assert (m.spread(xt) >= m.floor).all()


def test_cqr_adapts_and_covers():
    rng = np.random.default_rng(4)
    (xa, ya), (xc, yc), (xt, yt) = split(rng, (4000, 1000, 5000))
    q = lambda a: GradientBoostingRegressor(loss="quantile", alpha=a, random_state=0)
    m = ConformalizedQuantileRegression(q(0.05), q(0.95), 0.1).fit(xa, ya).calibrate(xc, yc)
    lo, hi = m.interval(xt)
    assert metrics.coverage(lo, hi, yt) == pytest.approx(0.9, abs=0.03)
    groups = (np.abs(xt[:, 0]) > 1.0).astype(int)
    by = metrics.coverage_by_group(lo, hi, yt, groups)
    assert abs(by[0] - by[1]) < 0.06                         # near the target in both the easy and the hard region
    plain = SplitConformal(GradientBoostingRegressor(random_state=0), 0.1).fit(xa, ya).calibrate(xc, yc)
    by_plain = metrics.coverage_by_group(*plain.interval(xt), yt, groups)
    assert by_plain[0] - by_plain[1] > 0.1                   # constant-width intervals over-cover easy points and under-cover hard ones


def test_cqr_can_shrink_a_band_that_is_too_wide():
    rng = np.random.default_rng(5)
    (xa, ya), (xc, yc), _ = split(rng, (3000, 1000, 10))
    q = lambda a: GradientBoostingRegressor(loss="quantile", alpha=a, random_state=0)
    assert ConformalizedQuantileRegression(q(0.005), q(0.995), 0.1).fit(xa, ya).calibrate(xc, yc).q < 0


def test_cv_plus_matches_a_direct_computation():
    rng = np.random.default_rng(6)
    X, y = data.heteroscedastic(30, rng)
    xt = rng.standard_normal((4, 3))
    m = CVPlus(LinearRegression, folds=30, alpha=0.2, seed=0).fit(X, y)
    lo, hi = m.interval(xt)
    for j in range(4):
        lows, highs = [], []
        for i in range(30):
            keep = np.arange(30) != i
            model = LinearRegression().fit(X[keep], y[keep])
            r = abs(y[i] - model.predict(X[i:i + 1])[0])
            p = model.predict(xt[j:j + 1])[0]
            lows.append(p - r)
            highs.append(p + r)
        assert lo[j] == pytest.approx(np.sort(lows)[int(np.floor(0.2 * 31)) - 1])
        assert hi[j] == pytest.approx(np.sort(highs)[int(np.ceil(0.8 * 31)) - 1])


def test_cv_plus_covers_and_uses_all_the_data():
    rng = np.random.default_rng(7)
    cov = []
    for _ in range(80):
        X, y = data.heteroscedastic(100, rng)
        xt, yt = data.heteroscedastic(500, rng)
        m = CVPlus(LinearRegression, folds=10, alpha=0.1, seed=0).fit(X, y)
        cov.append(metrics.coverage(*m.interval(xt), yt))
        assert len(m.models) == 10 and len(m.residuals) == 100
    assert np.mean(cov) > 0.88
