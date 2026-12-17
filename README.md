# Conformal Prediction: Uncertainty Quantification With Coverage Guarantees, From Scratch

**Prediction intervals and prediction sets that contain the truth 90% of the time, for any model and any data distribution, with every claim checked by simulation. Covers split conformal, CQR, CV+ and jackknife+, adaptive prediction sets, covariate shift and drifting data.**

![The guarantee, and why calibration data must be held out](results/figures/fig1_guarantee.png)

A model that says "the price will be 412" is less useful than one that says "between 390 and 440, and I am right about such ranges nine times in ten". Most ways of producing that second statement depend on the model being correct about its own uncertainty. Conformal prediction does not. It wraps any model, uses a held-out calibration set to measure how wrong the model actually is, and returns intervals with a coverage guarantee that is a mathematical fact, not an approximation.

This repository implements the main methods and then tries to break them: small calibration sets, bad models, noisy regions, shifted inputs, drifting streams. Where the guarantee holds the simulations confirm it to a tenth of a percent; where it does not apply, they show what is lost and which method repairs it.

Python with NumPy and SciPy. scikit-learn supplies the underlying models only. About 1,300 lines including 52 tests.

| Question | Measured answer |
|---|---|
| Does the guarantee hold? | Yes, exactly: with 10 calibration points 90.9% (theory 90.9%), with 2,000 points 90.0%. |
| Does it need a good model? | No. A model that always predicts the mean gets 89.9% coverage. Its intervals are 46% wider. |
| Can I skip the held-out set and use training errors? | No. With a random forest that gives 58% coverage instead of 90%. |
| Is 90% on average 90% everywhere? | No. Ordinary intervals cover 99.7% of easy points and 53.8% of hard ones. CQR: 91.7% and 84.6%. |
| What if test inputs differ from calibration inputs? | Coverage falls to 64%. Weighting the calibration points restores 90% or more. |
| What if the data drift over time? | Calibrating once gives 63%. Adaptive conformal inference holds 90.0%. |

All regression problems are synthetic so that the truth is known; classification uses the scikit-learn digits with noise added.

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [The idea in one paragraph](#2-the-idea-in-one-paragraph)
3. [What is implemented](#3-what-is-implemented)
4. [Using it](#4-using-it)
5. [Results](#5-results)
6. [What did not work](#6-what-did-not-work)
7. [Limitations](#7-limitations)
8. [Reproducing](#8-reproducing)
9. [Repository layout](#9-repository-layout)
10. [Testing](#10-testing)
11. [References](#11-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **Average coverage matches the formula `⌈(n+1)(1−α)⌉/(n+1)` to within 0.1 points** at every calibration size from 10 to 2,000. | §5.1 |
| 2 | **The guarantee is an average over calibration sets, and one set can be unlucky.** With 100 calibration points, 1 set in 20 gives under 84.9% on its future data. With 2,000: under 88.4%. | §5.1 |
| 3 | **Thresholds from training errors fail in proportion to overfitting**: 90% for a linear model, 82% for boosting, 58% for a random forest. | §5.1 |
| 4 | **Model quality buys width, not coverage.** Mean-only, linear and boosted models all cover 90%; widths are 3.75, 3.18 and 2.57. | §5.2 |
| 5 | **Constant-width intervals hide a 46-point gap in coverage** between quiet and noisy regions. Normalised intervals and CQR cut it to 6 and 7 points and are also narrower overall. | §5.3 |
| 6 | **Quantile regression alone under-covers** (87.5%); the conformal step adds 0.13 of width and brings it to 90.0%. | §5.3 |
| 7 | **CV+ and jackknife+ are steadier than splitting when data are scarce**: same coverage, and half the run-to-run variation in width (8 against 16). The average width is almost the same. | §5.4 |
| 8 | **For classification, smaller sets and fairer sets pull in opposite directions.** LAC gives 1.59 labels per set and covers its worst digit 74.5% of the time; APS gives 2.03 and 81.3%. | §5.5 |
| 9 | **Under covariate shift the fix has a price.** Weighted conformal restores coverage, with intervals 2.3 times wider at a two-standard-deviation shift, and 9% of them infinite. | §5.6 |
| 10 | **Under drift, long-run coverage is easy and local coverage is a trade-off.** Every adaptive setting gives 90.0% overall; the worst 250-step stretch ranges from 74.5% to 88.4% depending on how fast it adapts, and the fastest setting returns infinite intervals 7% of the time. | §5.7 |

---

## 2. The idea in one paragraph

Train any model. On a calibration set the model has not seen, compute a *score* for each point that says how wrong the model was (for regression, the absolute error). Sort the `n` scores. A new point's score is equally likely to fall in any of the `n + 1` gaps between and around them, provided the new point and the calibration points are exchangeable (drawn the same way, in no special order). So it is below the `k`-th smallest score with probability `k/(n+1)`. Choose `k = ⌈(n+1)(1−α)⌉`, call that score `q`, and predict "model ± q". Nothing was assumed about the model or the distribution.

Everything else in this repository is a different choice of score, or a repair for when exchangeability fails. Derivations: [`docs/THEORY.md`](docs/THEORY.md).

---

## 3. What is implemented

| Module | Method | What it adds |
|---|---|---|
| `quantile.py` | conformal quantile; weighted quantile | the core, and its exact coverage law |
| `regression.py` | split conformal | constant-width intervals around any model |
| | normalised conformal | width proportional to a learned difficulty |
| | conformalized quantile regression (CQR) | calibrated quantile bands; asymmetric |
| | CV+ and jackknife+ | no data set aside for calibration |
| `classification.py` | LAC, APS, RAPS | label sets by three scores |
| | per-class calibration | coverage for every class separately |
| `shift.py` | weighted split conformal | test inputs from another distribution |
| | density-ratio estimation | learns the weights from unlabeled inputs |
| `online.py` | adaptive conformal inference | drifting streams |
| `metrics.py` | coverage, width, by group, by class, by set size | |

---

## 4. Using it

```python
from conformal.regression import ConformalizedQuantileRegression
from conformal.classification import ConformalClassifier

cqr = ConformalizedQuantileRegression(low_model, high_model, alpha=0.1)   # any models with fit / predict
cqr.fit(X_train, y_train).calibrate(X_cal, y_cal)
lower, upper = cqr.interval(X_new)

sets = ConformalClassifier("aps", alpha=0.1, include_top=True)
sets.calibrate(model.predict_proba(X_cal), y_cal, rng)
inside = sets.predict_sets(model.predict_proba(X_new), rng)              # boolean matrix: samples x labels
```

A runnable version: [`examples/quickstart.py`](examples/quickstart.py).

---

## 5. Results

Target coverage 90% throughout. Full tables: [`results/tables.md`](results/tables.md).

### 5.1 The guarantee

The figure at the top. 5,000 random calibration sets per size; coverage measured on 2,000 new points each.

| Calibration points | Mean coverage | Theory | 5th percentile | Sets below 90% |
|---:|---:|---:|---:|---:|
| 10 | 90.9% | 90.9% | 74.4% | 35% |
| 50 | 90.1% | 90.2% | 82.2% | 44% |
| 100 | 90.2% | 90.1% | 84.9% | 45% |
| 500 | 90.0% | 90.0% | 87.5% | 47% |
| 2,000 | 90.0% | 90.0% | 88.4% | 49% |

- **The mean is exact**, and slightly above 90% for small sets because of the rounding up in `k`.
- **Nearly half of all calibration sets give slightly under 90%** on their own future data. The promise is about the average over calibration sets. For one fixed set the coverage is a Beta-distributed random number, tightly concentrated only when the set is large. The measured spread matches the Beta law (8.4 against 8.3 points at `n = 10`).
- **Held-out data are not optional.** A model's errors on its own training data are smaller than its errors on new data, by an amount that depends on how much it memorised.

### 5.2 Model quality

| Model | Its error (RMSE) | Coverage | Mean width |
|---|---:|---:|---:|
| Always predict the mean | 1.16 | 89.9% | 3.75 |
| Linear model | 1.01 | 90.1% | 3.18 |
| Gradient boosting | 0.81 | 90.2% | 2.57 |

Conformal prediction is honest about a bad model: it does not hide the errors, it reports them as width.

### 5.3 Easy regions and hard regions

![Coverage and width by region](results/figures/fig2_adaptivity.png)

The noise in this problem grows with `|x|`. Coverage by region:

| Method | Overall | Width | `\|x\|` < 0.5 | 0.5–1 | 1–1.5 | 1.5–2 | > 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Split conformal | 89.8% | 2.50 | 99.7% | 94.2% | 81.2% | 68.4% | 53.8% |
| Normalised | 90.2% | 2.43 | 91.5% | 90.0% | 89.5% | 89.2% | 85.5% |
| CQR | 90.0% | 2.31 | 91.7% | 90.9% | 87.5% | 88.1% | 84.6% |
| Quantile regression, uncalibrated | 87.5% | 2.18 | 87.9% | 88.9% | 85.7% | 86.9% | 83.6% |

- **All three conformal methods keep the promise** (about 90% overall) and only two of them are useful to someone whose inputs are in the noisy region.
- **Adaptive methods track the ideal width** (the right panel's dotted line, computed from the true noise) closely up to `|x| = 2` and are too narrow beyond it, where training data are rare.
- **Coverage per region is not guaranteed by any of them.** It is as good as the underlying difficulty or quantile model.

### 5.4 Little data

Diabetes data, 200 points available, linear model, 200 random draws.

| Method | Coverage | Mean width | Variation of width between draws |
|---|---:|---:|---:|
| Split conformal (100 to fit, 100 to calibrate) | 89.8% | 189 | 16 |
| CV+, 10 folds | 90.4% | 186 | 8 |
| Jackknife+ (200 fits) | 90.2% | 185 | 8 |

CV+ uses every point both for fitting and for calibration. The gain in average width is 2%; the gain in reliability is a halving of the variation. Jackknife+ costs 20 times more than CV+ for no further benefit here.

### 5.5 Classification

![Prediction sets](results/figures/fig3_classification.png)

Digits with pixel noise; a logistic regression that is right 78.5% of the time. 200 calibration/test splits.

| Method | Coverage | Labels per set | Worst digit | Empty sets | Coverage when the set has 1 / 2 / 3 / 4+ labels |
|---|---:|---:|---:|---:|---|
| LAC | 90.2% | 1.59 | 74.5% | 0.2% | 92.5 / 87.8 / 91.5 / 91.1 |
| APS | 90.1% | 2.03 | 81.3% | 2.8% | 96.1 / 92.5 / 90.6 / 86.2 |
| APS, not randomised | 90.2% | 2.71 | 82.2% | 5.7% | 97.3 / 96.9 / 95.6 / 93.7 |
| APS, top label always included | 93.1% | 2.07 | 82.2% | 0% | 96.5 / 92.8 / 90.6 / 86.0 |
| RAPS | 90.2% | 1.99 | 80.8% | 2.5% | 96.6 / 92.5 / 89.3 / 82.7 |
| LAC, calibrated per class | 91.0% | 1.83 | 81.5% | 0.3% | 92.7 / 89.3 / 92.8 / 94.8 |

- **A 78%-accurate classifier becomes a 90%-reliable one** at the cost of answering with 1.6 to 2 labels on average.
- **LAC is the most efficient and the least fair**: one digit is covered 74.5% of the time.
- **Per-class calibration repairs the worst digit** (81.5%) for a quarter of a label more. It cannot reach 90% per class here, since each class has only about 50 calibration points.
- **Randomisation in APS is worth 0.7 labels per set** at the same coverage.
- **APS did not give even coverage across set sizes** on this data (96% for single-label sets, 86% for sets of four or more), although it does in simulation with a perfectly calibrated classifier. Its adaptivity is only as good as the model's probabilities.

### 5.6 Covariate shift

![Covariate shift](results/figures/fig4_covariate_shift.png)

Test inputs are moved toward the noisy region by `s` standard deviations; calibration inputs are not.

| Shift | Ordinary conformal | Weighted, true ratio | Weighted, learned ratio | Width, weighted ÷ ordinary | Infinite intervals | Effective calibration points |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 89.9% | 89.9% | 89.9% | 1.0 | 0% | 1,000 |
| 0.5 | 88.0% | 90.3% | 90.3% | 1.1 | 0% | 779 |
| 1 | 82.1% | 90.3% | 90.3% | 1.4 | 0% | 371 |
| 1.5 | 73.5% | 91.1% | 90.9% | 1.8 | 0.8% | 142 |
| 2 | 63.6% | 92.9% | 92.7% | 2.3 | 8.9% | 55 |

- **The density ratio can be learned from unlabeled inputs alone**, by training a classifier to tell calibration inputs from test inputs: the learned weights give the same coverage as the true ones.
- **The repair consumes calibration data.** At a shift of 2, the 1,000 weighted points are worth 55, and when a test point is far outside the calibration data the method correctly answers "I cannot bound this" with an infinite interval.

### 5.7 Drift

![Drift](results/figures/fig5_drift.png)

A stream of 6,000 errors whose scale changes over time.

| | Errors grow threefold: coverage | worst 250 steps | Errors double then return: coverage | worst 250 steps | Infinite intervals |
|---|---:|---:|---:|---:|---:|
| Calibrate once | 62.7% | 41.4% | 78.8% | 52.0% | 0% |
| Rolling window of 500 | 88.5% | 82.9% | 89.7% | 70.0% | 0% |
| Adaptive, γ = 0.001 | 89.8% | 84.5% | 90.1% | 74.5% | 0% |
| Adaptive, γ = 0.005 | 90.0% | 85.8% | 90.0% | 82.1% | 0% |
| Adaptive, γ = 0.02 | 90.0% | 87.6% | 90.0% | 85.7% | 0.3% |
| Adaptive, γ = 0.1 | 90.0% | 88.8% | 90.0% | 88.4% | 7% |

- **A rolling window follows slow drift and is caught out by a jump**: it needs hundreds of steps to refill.
- **Adaptive conformal inference** raises its target after each miss and lowers it after each hit. Its long-run coverage is 90.0% on every stream, including a test stream in which every score is larger than all before it.
- **The step size γ is a real choice.** Small values react slowly; large values react fast and oscillate, sometimes asking for more than 100% coverage, which means an infinite interval.

---

## 6. What did not work

- **My description of randomised APS was wrong.** I wrote, and tested, that without randomisation APS "over-covers". It does not: both versions cover 90%. What changes is the size of the sets (2.71 against 2.03). The test had passed by chance on one draw. The docstring and the test now say what is true.
- **Empty prediction sets surprised me.** APS returned no label at all for 3% to 6% of samples: when the model is very sure, even its top label can score above the threshold. An empty set is a legitimate output but an awkward one, so there is now an `include_top` option. It raises coverage to 93.1%, so it is off by default to keep the stated coverage exact.
- **APS's promise of even coverage across difficulty did not hold on real data** (§5.5).
- **I expected CV+ to give clearly narrower intervals** than splitting. The average is 2% narrower. The benefit is stability.
- **A test threshold was too optimistic**: LAC's coverage gap between easy and hard samples was 6 points in simulation, where I had asserted 10.
- **Weighted conformal over-covers at large shifts** (92.9%), because the weights are so uneven that the quantile is set by a handful of points.

---

## 7. Limitations

- **Marginal guarantees only.** Nothing here guarantees coverage for a particular input, group or class, except per-class calibration (which needs enough data per class).
- **Synthetic regression data** with one simple noise pattern. Real heteroscedasticity is messier and difficulty models are worse.
- **One small classification dataset**, ten classes. RAPS is designed for hundreds of classes and has little to do here.
- **Covariate shift only.** If the relation between inputs and outputs changes (label shift, concept drift), weighting by inputs does not help.
- **The shift is one-dimensional and Gaussian**, so the density ratio is easy to learn. In high dimensions it is the hard part.
- **Adaptive conformal inference is run on scores from a fixed model**; no model is retrained along the stream.
- **No full (transductive) conformal prediction, no conformal risk control, no multi-output or structured outputs.**
- **The `1 − 2α` worst-case bound of CV+/jackknife+ is not probed**; only typical behaviour is measured.

---

## 8. Reproducing

Requirements: Python 3.10 or later, NumPy, SciPy, scikit-learn, Matplotlib, pytest.

```bash
pip install -r requirements.txt
python3 -m pytest -q               # 52 tests, about 6 seconds
python3 experiments/run_all.py     # about 2 minutes
python3 scripts/report.py
python3 examples/quickstart.py
```

One seed drives all experiments; numbers reproduce on the same library versions.

---

## 9. Repository layout

```
conformal/
  quantile.py        the conformal quantile, its coverage law, the weighted version
  regression.py      split, normalised, CQR, CV+ / jackknife+
  classification.py  LAC, APS, RAPS; per-class calibration
  shift.py           weighted conformal and density-ratio estimation
  online.py          adaptive conformal inference
  metrics.py         coverage and size, overall and by group
  data.py            synthetic problems with known structure
experiments/
  run_all.py         seven experiments
scripts/
  report.py          figures and tables
examples/            a short program
tests/               52 tests
results/             measurements, tables, figures
docs/
  THEORY.md          the proofs, in plain steps
  DESIGN.md          implementation notes
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 10. Testing

- **The coverage formula**: for 12 combinations of calibration size and target, simulated coverage over 60,000 trials equals `⌈(n+1)(1−α)⌉/(n+1)` within 0.6 points; it holds for Cauchy, heavy-tailed and near-discrete scores alike.
- **The Beta law** for the coverage of a fixed calibration set matches in mean and spread.
- **Weighted quantile** reduces to the ordinary one with equal weights, moves toward heavy points, and returns infinity for an overwhelming test weight.
- **Split conformal** equals a hand computation; covers with a constant model; a better model narrows intervals without changing coverage.
- **Normalised and CQR** widen where noise is larger; CQR can also narrow a band that is too wide (negative correction).
- **CV+** equals a direct leave-one-out computation point by point.
- **Classification scores** on hand examples for LAC, APS (with and without randomisation) and RAPS; coverage at target for all three; per-class calibration repairs a neglected class; including the top label removes empty sets and cannot lower coverage.
- **Covariate shift**: plain conformal loses coverage, true weights restore it, learned weights track the true ratio (correlation above 0.99 in logs).
- **Adaptive conformal inference**: the update rule by hand; long-run miss rate 10% on three drifting streams and on an adversarial one.

---

## 11. References

- Vovk, Gammerman, Shafer. *Algorithmic Learning in a Random World.* Springer, 2005.
- Lei, G'Sell, Rinaldo, Tibshirani, Wasserman. *Distribution-Free Predictive Inference for Regression.* JASA, 2018. (Split conformal.)
- Romano, Patterson, Candès. *Conformalized Quantile Regression.* NeurIPS 2019.
- Barber, Candès, Ramdas, Tibshirani. *Predictive Inference with the Jackknife+.* Annals of Statistics, 2021.
- Sadinle, Lei, Wasserman. *Least Ambiguous Set-Valued Classifiers with Bounded Error Levels.* JASA, 2019. (LAC.)
- Romano, Sesia, Candès. *Classification with Valid and Adaptive Coverage.* NeurIPS 2020. (APS.)
- Angelopoulos, Bates, Malik, Jordan. *Uncertainty Sets for Image Classifiers using Conformal Prediction.* ICLR 2021. (RAPS.)
- Tibshirani, Barber, Candès, Ramdas. *Conformal Prediction Under Covariate Shift.* NeurIPS 2019.
- Gibbs, Candès. *Adaptive Conformal Inference Under Distribution Shift.* NeurIPS 2021.
- Angelopoulos, Bates. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.* 2021.

## Licence

MIT. See [LICENSE](LICENSE).
