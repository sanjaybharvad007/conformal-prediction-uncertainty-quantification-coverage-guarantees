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
