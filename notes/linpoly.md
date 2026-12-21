# Linear and polynomial regression with EML terms (`linpoly.py`)
Run: `python linpoly.py lin | poly | growth | mixed | plot`. Results: `results/linpoly_{linear,poly,growth,mixed}.jsonl`. Figure: `figures/linpoly.png`.

## Model
- **Linear term:** eml(1, eml(x, 1)) = e − ln(eˣ) = e − x. It is depth 2 and real for every real x, so negatives are fine (asserted: imag = 0, |T − (e − x)| < 1e-12).
- **Monomial unit:** exp(Σ c_j Log x_j), with Log the principal complex log. A negative x_j adds iπc_j, so integer exponents give a real value.
  - Asserted on every column: |Im| ≤ 1e-12·max|Re|, and Re matches Π x_j^c_j to 1e-10.
  - The library of degree ≤ d is all C(p+d, d) − 1 monomials.
- **Model:** y = a + Σ z_k b_k T_k + N(0, s²), with a Zellner g-prior on b (g = N) and a beta-binomial(1,1) prior on |z|. This is Scott–Berger multiplicity control.
  - p(z | y) is closed form: (N−1−k)/2·log(1+g) − (N−1)/2·log(1 + g(1−R²)).
  - All subsets of size ≤ kmax are enumerated exactly when there are ≤ 3e6 of them (batched solves, about 1.3M subsets/s on one core).
  - Otherwise a beam is used: the 100 best sets of each size, then 3 rounds of single swaps around the 20 best.
- **Honest framing:** with only these columns, "EML linear regression" *is* Bayesian variable selection on x, and "EML polynomial" *is* BMS over PolynomialFeatures. EML contributes the grammar (why these columns exist), not a new estimator.

## 1. Linear regression (N = 100, noise sd 1, a = 1, |β| ~ U[0.5, 2], x ~ N(0, Σ) with Σ_ij = ρ^|i−j|, 20 seeds)
Columns: exact support match rate / mean false positives / mean false negatives / coefficient RMSE.
- EML support is the median-probability model (PIP > 0.5), and its coefficients are the BMA means.
- OLS support is |t| > 1.96.
- "wide" is the full `wide_eml` pipeline over the whole depth-2 pure-EML library (~200–1,400 columns, no monomial units). It counts as a success only if every selected column is exactly affine in one x_j.

| p | β | ρ | EML lin + exact BMS | OLS (t-test) | LassoCV | wide_eml, full D=2 library |
|---|---|---|---|---|---|---|
| 5 | 3 nonzero | 0 | .80 / .25 / 0 / .082 | .90 / .10 / 0 / .102 | .10 / 1.6 / 0 / .098 | .50 |
| 5 | 3 nonzero | .8 | .65 / .20 / .15 / .172 | .65 / .15 / .20 / .194 | .20 / 1.1 / .05 / .175 | .25 |
| 5 | dense | 0 | 1.0 / 0 / 0 / .092 | 1.0 / 0 / 0 / .092 | 1.0 / 0 / 0 / .093 | – |
| 5 | dense | .8 | 1.0 / 0 / 0 / .187 | .90 / 0 / .10 / .166 | .95 / 0 / .05 / .184 | – |
| 10 | 3 nonzero | 0 | .75 / .25 / 0 / **.064** | .60 / .45 / 0 / .108 | .15 / 2.9 / 0 / .090 | .30 |
| 10 | 3 nonzero | .8 | **.85** / .10 / .15 / **.122** | .80 / .25 / .10 / .209 | .05 / 4.0 / .05 / .181 | .15 |
| 10 | dense | 0 | 1.0 / 0 / 0 / .100 | 1.0 / 0 / 0 / .101 | 1.0 / 0 / 0 / .103 | – |
| 10 | dense | .8 | **.95** / 0 / .05 / .219 | .70 / 0 / .45 / .206 | .95 / 0 / .05 / .211 | – |

- p = 10 is 1,024 subsets, scored in 10 ms. Figure panel (a) shows the coefficients for the p = 10, sparse, ρ = .8 case.
- **Sparse truth:** BMA shrinks the null coefficients to ~0 and halves OLS's coefficient error. Lasso finds the truth but almost never the exact support (1–4 false positives; the CV-optimal λ over-selects, as is known).
- **Dense truth:** all three methods are equivalent.
- **The full EML library hurts linear data (15–50%).** Cheaper distractors such as exp(x_j) (depth 1) and eml(x_i, eˣʲ) = e^{x_i} − x_j (one tree absorbing two terms) fit small or noisy linear effects about as well, and cost fewer bits.
  - Linear regression is easy in EML only if the library is restricted to the linear terms. A grammar-wide prior does not prefer "linear".

## 2. Linear plus nonlinear, and random sparse polynomials (p = 5, x ~ U[−2, 2], 20 seeds)
Named example: y = 1 + x1 − .8x2 + .6x3 + 1.2x4 − .5x5 + .5x1x2 + .3x3² + N(0, .5²), x ~ N(0,1), N = 300, degree-2 library (K = 20, 263,950 subsets, exhaustive, 0.7 s).
- EML exact BMS recovers the exact support in 19/20 runs. Every true term has PIP 1.000, and every false term has mean PIP ≤ .056 (panel e).
- STLSQ recovers 20/20, and LassoCV 0/20 (5.4 false positives).

Random polynomials: 4–6 terms, at least one of degree d, |coefficients| ~ U[.5, 2]. The library is all monomials of degree ≤ d, and kmax = 8.
Each cell is exact support recovery (mean false positives / mean false negatives).

| d | K = C(5+d,d)−1 | search | EML (easy: N=300, σ=.2 sd f) | STLSQ (easy) | Lasso (easy) | EML (hard: N=100, σ=.5 sd f) | STLSQ (hard) | Lasso (hard) |
|---|---|---|---|---|---|---|---|---|
| 2 | 20 | exhaustive | .90 (.1/0) | .95 | 0 (7.2 FP) | .70 (.2/.2) | .55 | 0 |
| 3 | 55 | beam (~32k sets, 0.7 s) | .85 | .80 | 0 (12 FP) | .50 (.2/.65) | .20 | 0 |
| 4 | 125 | beam (~90k, 1.9 s) | .95 | .80 | 0 (16 FP) | .35 (.2/.85) | .05 | 0 |
| 5 | 251 | beam (~210k, 3.8 s) | .70 (.2/.2) | .50 | 0 (21 FP) | .05 (.8/2.0) | 0 | 0 |
| 6 | 461 | beam (~430k, 8.7 s) | .65 (.2/.4) | .15 | 0 (25 FP) | .10 (.7/2.2) | 0 | 0 |

- **The beam never failed the search.** In all 220 runs, the true set never scored above the MAP set, so every EML miss is a posterior miss.
  - The data do not support a small low-degree term once x⁵, x⁶ columns are present. Misses are mostly false negatives: true terms dropped, not junk added.
- Coefficient RMSE (median) for EML is .008–.018 in the easy regime, vs .025–.031 for lasso.

## 3. Library growth (`results/linpoly_growth.jsonl`, kmax = 6, panel c)
Times are measured on 1 core while the machine was oversubscribed (load ~19 on 4 cores), so treat them as upper bounds.

| p | d | K | subsets ≤ 6 | exhaustive at 1.3M/s | beam, measured (true set found?) |
|---|---|---|---|---|---|
| 2 | 5 | 20 | 6.0e4 | 0.05 s | 0.1 s (exhaustive, yes) |
| 5 | 2 | 20 | 6.0e4 | 0.05 s | 0.1 s (exhaustive, yes) |
| 5 | 3 | 55 | 3.3e7 | 25 s | 0.6 s (yes) |
| 5 | 4 | 125 | 4.9e9 | 1.0 h | 1.2 s (yes) |
| 5 | 5 | 251 | 3.4e11 | 2.9 days | 3.3 s (yes) |
| 10 | 1 | 10 | 848 (2¹⁰ = 1,024 all) | <1 ms | (exhaustive, yes) |
| 10 | 2 | 65 | 9.2e7 | 69 s | 0.5 s (yes) |
| 10 | 3 | 285 | 7.2e11 | 6 days | 4.2 s (yes) |
| 10 | 4 | 1,000 | 1.4e15 | 33 years | 15 s (yes) |
| 10 | 5 | 3,002 | 1.0e18 | — | 56 s (yes) |

- **Where exhaustive enumeration stops:** at about 1e9 subsets (minutes). That covers p = 5 up to d = 3, and p = 10 up to d = 2 (quadratic with all interactions).
- **Beyond that**, proposals are needed: beam, MCMC over z, or SVI. Here the beam was enough. Because p(z|y) is closed form, MC3 / Gibbs over z would give honest PIPs at the same cost per step.
  - The beam's PIPs are normalized over visited sets only, so they are optimistic.

## 4. Where pure EML adds value: y = 2x1x2 + 3e^(−x3) + ln x4 (x ∈ U[.5, 3]⁵, x5 a distractor, N = 300, 5 seeds)
**Library** (~2,200–2,300 distinct columns, 6–10 s per fit):
- the depth-2 pure-EML library;
- monomial units over ≤ 2 variables;
- exp(T) = eml(T, 1) for every depth-2 tree T. This is needed because e^(−x3) = e^(−e)·eml(eml(1, eml(x3, 1)), 1) is depth 3.

| noise sd | recovered (refit max rel. err < 1e-8) | top formula | gap (top − truth, nats) | R² in box: EML / poly-3 lasso / poly-4 lasso |
|---|---|---|---|---|
| .02 | **5/5** | a + 2x1x2 + c·exp(e − x3) + ln x4 | 0 | 1.000000 / .9996 / .9995 |
| .1 | 1/5 | the 4 misses: 2x1x2 + ln x4 + b·eˣ³ + c·ln x3 (or similar) | 0.5–5.0 | .99995 / .9995 / .9995 |

- **Polynomial lasso cannot represent the target, but it approximates it well inside the box (R² .9995).** The difference shows outside the box (panel d):
  - the EML formula follows ln x4 → −∞ as x4 → 0 and the flat e^(−x3) tail;
  - the cubic and quartic lasso fits go flat below the box and turn upward above it.
- At σ = .1 the truth loses by 0.5–5 nats to a cheaper 2-term stand-in for e^(−x3). This is a posterior miss, not a search miss: the truth is among the scored candidates.

## Verdict
1. **Linear regression (p ≤ 10):** use the e − x_j columns with exact enumeration. It matches or beats OLS and lasso on support and coefficients, but it is just Bayesian variable selection. Inside the full EML grammar, linear terms lose to cheaper exp-type distractors, so "linear" must be a designated sub-library.
2. **Linear plus a few products/squares:** easy and exact (19/20, all true PIPs = 1) with integer monomial units. Complex-log evaluation with negative x is exact to 1e-12.
3. **Polynomial degree:** easy up to d = 4 at p = 5 with good data (≥ 85% exact support). It degrades at d = 5–6 and with N = 100 / 50% noise (≤ 35% at d ≥ 4). The limit is the data, never the search. STLSQ is close at low degree and falls off faster. CV-lasso never gets the exact support.
4. **Compute:** exhaustive enumeration is fine up to about 1e9 subsets (p = 5, d ≤ 3; p = 10, d ≤ 2). Beyond that a beam/MCMC over z is needed, and it remains cheap up to K ≈ 3,000 columns.
5. **The real EML value-add is non-polynomial terms** (exp, log, depth-3 exp-of-affine) alongside monomials. They are recovered exactly at low noise and extrapolate correctly where polynomials fail. At higher noise the posterior prefers cheaper stand-ins, so the formula prior (bits per tree) matters more than the search.
