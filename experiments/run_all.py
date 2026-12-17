"""Run every experiment and write results/results.json.

    python3 experiments/run_all.py            # about five minutes
    python3 experiments/run_all.py --quick    # under a minute, for CI
"""
import argparse
import json
import pathlib
import sys
import time
import warnings

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.datasets import load_diabetes  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402

from conformal import data, metrics, online  # noqa: E402
from conformal.classification import ConformalClassifier  # noqa: E402
from conformal.quantile import conformal_quantile, coverage_beta, expected_coverage  # noqa: E402
from conformal.regression import ConformalizedQuantileRegression, CVPlus, NormalizedConformal, SplitConformal  # noqa: E402
from conformal.shift import WeightedSplitConformal, effective_sample_size, estimate_weights  # noqa: E402

warnings.filterwarnings("ignore")
ALPHA = 0.1


class Constant:
    def fit(self, X, y):
        self.mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean)


def gbr(seed=0, **kw):
    return GradientBoostingRegressor(n_estimators=100, random_state=seed, **kw)
