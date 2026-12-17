"""Intervals for a regression model and label sets for a classifier, in a few lines.

    python3 examples/quickstart.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from conformal import data, metrics  # noqa: E402
from conformal.classification import ConformalClassifier  # noqa: E402
from conformal.regression import ConformalizedQuantileRegression  # noqa: E402

rng = np.random.default_rng(0)

# --- regression: a 90% interval around every prediction ---------------------
(x_train, y_train), (x_cal, y_cal), (x_test, y_test) = (data.heteroscedastic(n, rng) for n in (3000, 1000, 5))
quantile = lambda a: GradientBoostingRegressor(loss="quantile", alpha=a, random_state=0)
cqr = ConformalizedQuantileRegression(quantile(0.05), quantile(0.95), alpha=0.1).fit(x_train, y_train).calibrate(x_cal, y_cal)
low, high = cqr.interval(x_test)
print("regression, 90% intervals")
for lo, hi, y in zip(low, high, y_test):
    print(f"  [{lo:6.2f}, {hi:6.2f}]   true value {y:6.2f}   {'inside' if lo <= y <= hi else 'MISSED'}")

# --- classification: a set of labels that contains the right one 90% of the time
X, y = data.noisy_digits(rng)
idx = rng.permutation(len(X))
train, cal, test = idx[:700], idx[700:1200], idx[1200:]
model = LogisticRegression(max_iter=300, C=0.05).fit(X[train] / 16, y[train])
sets_maker = ConformalClassifier("aps", alpha=0.1, include_top=True).calibrate(model.predict_proba(X[cal] / 16), y[cal], rng)
sets = sets_maker.predict_sets(model.predict_proba(X[test] / 16), rng)
print(f"\nclassification: the model alone is right {100 * model.score(X[test] / 16, y[test]):.0f}% of the time")
print(f"its label sets contain the truth {100 * metrics.set_coverage(sets, y[test]):.0f}% of the time, with {metrics.mean_set_size(sets):.1f} labels on average")
for i in range(5):
    print(f"  true digit {y[test][i]}   set {np.nonzero(sets[i])[0].tolist()}")
