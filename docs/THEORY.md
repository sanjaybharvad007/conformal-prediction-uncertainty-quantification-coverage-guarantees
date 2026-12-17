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
