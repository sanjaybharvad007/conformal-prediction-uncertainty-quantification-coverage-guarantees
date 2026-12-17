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


def guarantee(rng, reps):
    """Coverage over many calibration sets, against the exact theory."""
    xa, ya = data.heteroscedastic(3000, rng)
    model = gbr().fit(xa, ya)
    xp, yp = data.heteroscedastic(200_000, rng)
    pool = np.abs(yp - model.predict(xp))
    rows = []
    for n in (10, 20, 50, 100, 500, 2000):
        cov = np.empty(reps)
        for r in range(reps):
            idx = rng.integers(len(pool), size=n + 2000)
            cov[r] = (pool[idx[n:]] <= conformal_quantile(pool[idx[:n]], ALPHA)).mean()
        a, b = coverage_beta(n, ALPHA)
        rows.append({"n": n, "mean": float(cov.mean()), "theory_mean": expected_coverage(n, ALPHA), "sd": float(cov.std()),
                     "theory_sd": float(stats.beta(a, b).std()) if b > 0 else 0.0, "p05": float(np.percentile(cov, 5)), "below_target": float((cov < 1 - ALPHA).mean())})
    # the shortcut that does not work: take the quantile of the errors on the training data itself
    naive = []
    for name, make in (("linear model", LinearRegression), ("gradient boosting", gbr), ("random forest", lambda: RandomForestRegressor(n_estimators=50, random_state=0, n_jobs=1))):
        cov_naive, cov_split = [], []
        for _ in range(max(3, reps // 400)):
            xa, ya = data.heteroscedastic(1000, rng)
            xt, yt = data.heteroscedastic(4000, rng)
            m = make().fit(xa, ya)
            q = np.quantile(np.abs(ya - m.predict(xa)), 1 - ALPHA)
            cov_naive.append(np.mean(np.abs(yt - m.predict(xt)) <= q))
            half = make().fit(xa[:500], ya[:500])
            q2 = conformal_quantile(np.abs(ya[500:] - half.predict(xa[500:])), ALPHA)
            cov_split.append(np.mean(np.abs(yt - half.predict(xt)) <= q2))
        naive.append({"model": name, "training_residuals": float(np.mean(cov_naive)), "split_conformal": float(np.mean(cov_split))})
    return {"by_size": rows, "naive": naive}


def adaptivity(rng, reps):
    """Same average coverage, very different coverage where it is hard."""
    edges = np.array([0.5, 1.0, 1.5, 2.0])
    labels = ["|x| < 0.5", "0.5 to 1", "1 to 1.5", "1.5 to 2", "|x| > 2"]
    acc = {}
    for r in range(reps):
        (xa, ya), (xc, yc), (xt, yt) = (data.heteroscedastic(n, rng) for n in (3000, 1000, 6000))
        q = lambda a: gbr(r, loss="quantile", alpha=a)
        methods = {
            "split conformal": SplitConformal(gbr(r), ALPHA),
            "normalised": NormalizedConformal(gbr(r), gbr(r + 1), ALPHA, seed=r),
            "quantile regression (CQR)": ConformalizedQuantileRegression(q(ALPHA / 2), q(1 - ALPHA / 2), ALPHA),
        }
        group = np.digitize(np.abs(xt[:, 0]), edges)
        for name, m in methods.items():
            lo, hi = m.fit(xa, ya).calibrate(xc, yc).interval(xt)
            by = metrics.coverage_by_group(lo, hi, yt, group)
            width = [float((hi - lo)[group == g].mean()) for g in range(5)]
            acc.setdefault(name, []).append([metrics.coverage(lo, hi, yt), metrics.mean_width(lo, hi)] + [by[g] for g in range(5)] + width)
        # the uncalibrated quantile band, for comparison
        lo, hi = methods["quantile regression (CQR)"].low_model.predict(xt), methods["quantile regression (CQR)"].high_model.predict(xt)
        acc.setdefault("quantile regression, not calibrated", []).append([metrics.coverage(lo, hi, yt), metrics.mean_width(lo, hi)] + [metrics.coverage_by_group(lo, hi, yt, group)[g] for g in range(5)] + [float((hi - lo)[group == g].mean()) for g in range(5)])
    out = {"groups": labels, "methods": {}}
    for name, rows in acc.items():
        m = np.mean(rows, axis=0)
        out["methods"][name] = {"coverage": float(m[0]), "width": float(m[1]), "by_group": m[2:7].tolist(), "width_by_group": m[7:12].tolist()}
    ideal = 2 * stats.norm.ppf(1 - ALPHA / 2) * np.array([np.mean(data.noise_sd(x)) for x in (np.c_[np.linspace(lo_, hi_, 50)] for lo_, hi_ in ((0, .5), (.5, 1), (1, 1.5), (1.5, 2), (2, 3)))])
    out["ideal_width_by_group"] = ideal.tolist()
    return out


def small_data(rng, reps):
    """With little data, is giving up half of it for calibration worth it?"""
    X, y = load_diabetes(return_X_y=True)
    acc = {}
    for _ in range(reps):
        idx = rng.permutation(len(X))
        tr, te = idx[:200], idx[200:]
        split = SplitConformal(LinearRegression(), ALPHA).fit(X[tr[:100]], y[tr[:100]]).calibrate(X[tr[100:]], y[tr[100:]])
        methods = {"split conformal (100 + 100)": split.interval(X[te]),
                   "CV+ with 10 folds": CVPlus(LinearRegression, 10, ALPHA, seed=0).fit(X[tr], y[tr]).interval(X[te]),
                   "jackknife+": CVPlus(LinearRegression, 200, ALPHA, seed=0).fit(X[tr], y[tr]).interval(X[te])}
        for name, (lo, hi) in methods.items():
            acc.setdefault(name, []).append((metrics.coverage(lo, hi, y[te]), metrics.mean_width(lo, hi)))
    return {name: {"coverage": float(np.mean([v[0] for v in vals])), "coverage_sd": float(np.std([v[0] for v in vals])),
                   "width": float(np.mean([v[1] for v in vals])), "width_sd": float(np.std([v[1] for v in vals]))} for name, vals in acc.items()}


def classification(rng, trainings, resplits):
    """Prediction sets on noisy digits."""
    X, y = data.noisy_digits(rng)
    X = X / 16.0
    configs = {"LAC": dict(method="lac", randomized=False), "APS": dict(method="aps"), "APS, not randomised": dict(method="aps", randomized=False),
               "APS, top label always included": dict(method="aps", include_top=True),
               "RAPS": dict(method="raps", lam=0.02, k_reg=2), "LAC, per class": dict(method="lac", randomized=False, per_class=True)}
    acc, accuracy, size_cov = {}, [], {}
    for t in range(trainings):
        idx = rng.permutation(len(X))
        tr, rest = idx[:700], idx[700:]
        clf = LogisticRegression(max_iter=300, C=0.05).fit(X[tr], y[tr])
        proba = clf.predict_proba(X[rest])
        accuracy.append(clf.score(X[rest], y[rest]))
        for _ in range(resplits):
            perm = rng.permutation(len(rest))
            cal, te = perm[:500], perm[500:]
            for name, kw in configs.items():
                c = ConformalClassifier(alpha=ALPHA, **kw).calibrate(proba[cal], y[rest][cal], rng)
                sets = c.predict_sets(proba[te], rng)
                by_class = metrics.coverage_by_class(sets, y[rest][te])
                acc.setdefault(name, []).append((metrics.set_coverage(sets, y[rest][te]), metrics.mean_set_size(sets), np.nanmin(by_class), float((sets.sum(1) == 1).mean()), float((sets.sum(1) == 0).mean())))
                hit, size = sets[np.arange(len(te)), y[rest][te]], np.minimum(sets.sum(1), 4)
                for s in range(1, 5):
                    if (size == s).sum() >= 5:
                        size_cov.setdefault(name, {}).setdefault(s, []).append(hit[size == s].mean())
    out = {"accuracy": float(np.mean(accuracy)), "methods": {}}
    for name, rows in acc.items():
        m = np.mean(rows, axis=0)
        out["methods"][name] = {"coverage": float(m[0]), "size": float(m[1]), "worst_class": float(m[2]), "singletons": float(m[3]), "empty": float(m[4]),
                                "by_size": {str(s): float(np.mean(v)) for s, v in sorted(size_cov[name].items())}}
    return out


def covariate_shift(rng, reps):
    xa, ya = data.heteroscedastic(3000, rng)
    model = gbr().fit(xa, ya)
    rows = []
    for shift in (0.0, 0.5, 1.0, 1.5, 2.0):
        acc = []
        for _ in range(reps):
            xc, yc = data.heteroscedastic(1000, rng)
            xt, yt = data.heteroscedastic(2000, rng, shift=shift)
            plain = SplitConformal(model, ALPHA).calibrate(xc, yc).interval(xt)
            true_w = lambda A, s=shift: data.shift_ratio(A, s)
            exact = WeightedSplitConformal(model, true_w, ALPHA).calibrate(xc, yc).interval(xt)
            est = WeightedSplitConformal(model, estimate_weights(xc, xt), ALPHA).calibrate(xc, yc).interval(xt)
            finite = np.isfinite(exact[1])
            acc.append((metrics.coverage(*plain, yt), metrics.coverage(*exact, yt), metrics.coverage(*est, yt), metrics.mean_width(*plain),
                        float(np.mean((exact[1] - exact[0])[finite])) if finite.any() else np.nan, float(1 - finite.mean()), effective_sample_size(true_w(xc))))
        m = np.nanmean(acc, axis=0)
        rows.append({"shift": shift, "plain": float(m[0]), "true_weights": float(m[1]), "estimated_weights": float(m[2]), "plain_width": float(m[3]),
                     "weighted_width": float(m[4]), "infinite_share": float(m[5]), "effective_sample_size": float(m[6])})
    return rows


def drift(rng, reps, length=6000):
    out = {}
    for kind in ("stable", "ramp", "jump"):
        acc, curves = {}, {}
        for _ in range(reps):
            scores, _ = data.drifting_scores(length, rng, kind)
            runs = {"calibrate once": online.fixed_calibration(scores, ALPHA, warmup=500)}
            for gamma in (0.0, 0.001, 0.005, 0.02, 0.1):
                q, miss, _ = online.adaptive_conformal(scores, ALPHA, gamma, window=500, warmup=500)
                runs["rolling window" if gamma == 0 else f"adaptive, gamma {gamma:g}"] = (q, miss)
            for name, (q, miss) in runs.items():
                local = np.convolve(miss, np.ones(250) / 250, mode="valid")
                finite = np.isfinite(q)
                acc.setdefault(name, []).append((1 - miss.mean(), 1 - local.max(), float(np.mean(q[finite])), float(1 - finite.mean())))
                curves.setdefault(name, []).append(1 - local[::50])
        out[kind] = {name: {"coverage": float(np.mean([v[0] for v in vals])), "worst_window": float(np.mean([v[1] for v in vals])), "threshold": float(np.mean([v[2] for v in vals])),
                            "infinite_share": float(np.mean([v[3] for v in vals])), "curve": np.mean(curves[name], axis=0).tolist()} for name, vals in acc.items()}
    return out


def model_quality(rng, reps):
    acc = {}
    for r in range(reps):
        (xa, ya), (xc, yc), (xt, yt) = (data.heteroscedastic(n, rng) for n in (2000, 1000, 4000))
        for name, model in (("predict the mean", Constant()), ("linear model", LinearRegression()), ("gradient boosting", gbr(r))):
            lo, hi = SplitConformal(model, ALPHA).fit(xa, ya).calibrate(xc, yc).interval(xt)
            acc.setdefault(name, []).append((metrics.coverage(lo, hi, yt), metrics.mean_width(lo, hi), float(np.sqrt(np.mean((model.predict(xt) - yt) ** 2)))))
    return {name: {"coverage": float(np.mean([v[0] for v in vals])), "width": float(np.mean([v[1] for v in vals])), "rmse": float(np.mean([v[2] for v in vals]))} for name, vals in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    args = ap.parse_args()
    q = args.quick
    rng = np.random.default_rng(2025)
    t0 = time.time()
    res = {"alpha": ALPHA}
    steps = [("guarantee", lambda: guarantee(rng, 300 if q else 5000)), ("adaptivity", lambda: adaptivity(rng, 2 if q else 30)), ("small_data", lambda: small_data(rng, 5 if q else 200)),
             ("classification", lambda: classification(rng, 2 if q else 20, 3 if q else 10)), ("covariate_shift", lambda: covariate_shift(rng, 5 if q else 100)),
             ("drift", lambda: drift(rng, 2 if q else 30, 2000 if q else 6000)), ("model_quality", lambda: model_quality(rng, 2 if q else 30))]
    for name, fn in steps:
        res[name] = fn()
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    res["seconds"] = time.time() - t0
    pathlib.Path(args.out).write_text(json.dumps(res))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
