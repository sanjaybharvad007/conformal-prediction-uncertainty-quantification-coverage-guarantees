# Theory

## Exchangeability

Random variables `Z₁ … Z_{n+1}` are exchangeable if their joint distribution is the same in every order. Independent draws from one distribution are exchangeable. So are draws without replacement from a finite pool.

## The rank argument

Let `S₁ … S_n` be calibration scores and `S_{n+1}` the test score, all exchangeable, with no ties. The rank of `S_{n+1}` among the `n + 1` values is uniform on `1 … n+1`: every ordering is equally likely, so every position is. Therefore, for the `k`-th smallest calibration score `S₍k₎`,

    P(S_{n+1} ≤ S₍k₎) = k / (n + 1)

With `k = ⌈(n+1)(1−α)⌉` this is at least `1 − α`, and at most `1 − α + 1/(n+1)`. If `k > n` the threshold is `+∞` and coverage is 1.

Nothing about the model entered, except that it was fixed before the calibration data were seen: that is what makes the scores exchangeable. Scores computed on the model's own training data are not exchangeable with a new point's score, which is why the shortcut in §5.1 fails.

## Coverage of one calibration set

Given the calibration set, the coverage over future points is `F(S₍k₎)` where `F` is the distribution function of the score. `F(S)` is uniform, so `F(S₍k₎)` is the `k`-th order statistic of `n` uniforms:

    coverage | calibration set  ~  Beta(k, n + 1 − k)

Its mean is `k/(n+1)` (the marginal guarantee) and its standard deviation about `sqrt(α(1−α)/n)`: 3 points at `n = 100`, 0.7 at `n = 2,000`.

## Split conformal regression

Score `|y − μ(x)|`. The event `S_{n+1} ≤ q` is `y ∈ [μ(x) − q, μ(x) + q]`.

## Normalised scores

Score `|y − μ(x)| / σ(x)` for any positive function `σ` fixed in advance. The interval is `μ(x) ± q σ(x)`. Coverage is the same; width now varies.

## Conformalized quantile regression

With fitted quantile functions `lo(x)` and `hi(x)`, score `max(lo(x) − y, y − hi(x))`: positive when `y` is outside the band (by how much), negative when inside (by its distance to the nearer edge). The interval is `[lo(x) − q, hi(x) + q]`. `q` may be negative, which shrinks a band that was too wide.

## CV+ and jackknife+

Let `μ₋ᵢ` be the model fitted without point `i`'s fold and `Rᵢ = |yᵢ − μ₋ᵢ(xᵢ)|`. The interval for a new `x` is

    [ ⌊α(n+1)⌋-th smallest of {μ₋ᵢ(x) − Rᵢ} ,  ⌈(1−α)(n+1)⌉-th smallest of {μ₋ᵢ(x) + Rᵢ} ]

Using each point's own left-out model on the test point (not one model fitted to everything) is what yields a guarantee: coverage at least `1 − 2α` always, and close to `1 − α` when the fitting procedure is stable.

## Classification scores

- **LAC**: `1 − p(y|x)`. The set is every label with probability at least `1 − q`.
- **APS**: sort labels by probability; the score of a label is the total probability of labels ranked above it, plus `U` times its own, `U` uniform on [0, 1]. If the probabilities are correct this score is uniform given `x`, so the sets have the right coverage conditionally on `x`, not only on average. If they are not correct, only the average is guaranteed.
- **RAPS**: APS plus `λ · max(0, rank − k_reg)`.

Calibrating separately on the calibration points of each class gives coverage at least `1 − α` within every class, because the argument above applies to each class's points on their own.

## Covariate shift

Suppose calibration inputs come from `P`, test inputs from `Q`, and `y | x` is the same. Let `w(x) = dQ/dP(x)`. The scores are no longer exchangeable but are *weighted* exchangeable, and the rank argument goes through with probabilities

    pᵢ = w(xᵢ) / (Σⱼ w(xⱼ) + w(x_test)),      p_test = w(x_test) / (same)

The threshold is the smallest calibration score at which the cumulative `pᵢ` reaches `1 − α`; if the calibration points never reach it, the threshold is `+∞`. `w` is needed only up to a constant.

Density ratio from a classifier: label calibration inputs 0 and test inputs 1 and fit `c(x) = P(label 1 | x)`. Then `w(x) ∝ c(x) / (1 − c(x))`.

## Adaptive conformal inference

Keep a working level `α_t`. At each step use the `1 − α_t` quantile of recent scores, observe whether the new score exceeds it (`err_t` = 1 or 0), and set

    α_{t+1} = α_t + γ (α − err_t)

Summing the updates gives `|mean of err − α| ≤ (max(α₁, 1−α₁) + γ) / (γ T)`: the long-run miss rate converges to `α` for every sequence of scores whatsoever, at rate `1/(γT)`. Larger `γ` converges faster and lets `α_t` wander outside [0, 1], where the interval is infinite or empty.
