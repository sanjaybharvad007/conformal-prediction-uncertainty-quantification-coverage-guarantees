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
