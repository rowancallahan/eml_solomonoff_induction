# What would normal noise as the only noise cost where lognormal noise is true? (written before any counted fit)

**Sets.** Side 1, lognormal is true: 843,000-843,199 (`family_logn.py`, conditions of the auditor, notes/family_plan.md on grid-audit). Half A (even seeds): the family's laws with a constant that keeps f > 0; half B (odd): power laws, products, exp of a sum. s = .05, .1, .2, .4. Side 2, normal is true: the 39 sets with y > 0 among 810,000-810,299 and 811,500-811,999, chosen by y only (810,300-810,599 are reserved by other sessions, 811,000-811,499 by the auditor).
**Arms.** `now`: normal and lognormal, the higher evidence answers. `normal only`: the normal one. Both come from ONE fit (`logn_run.py`), so normal only uses half the time; as a default it could use all of it. That makes the harm shown here an upper estimate as far as time matters.
**Measures.** Right terms (family_grade.py); squared and absolute error against BOTH targets: the mean f exp(s^2 / 2) and the median f. Relative to the variance / mean absolute deviation of the target, capped at 1.

**Marks, on the 200 sets of side 1, unit = set.**
- Harm in terms: right terms fall by 3 of 100 or more (median) with the 80% interval above 0.
- Harm in error: squared error against the MEAN (the target squared error has) rises by .01 or more with the 80% interval above 0. A lognormal answer prints the median, so before this comparison it is multiplied by exp(v / 2), v = its own residual variance of log y on the training rows (no truth in it). Otherwise even the true law would be charged .091 at s = .4 (rehearsal sets) by the choice of target alone. As printed, against both targets: described.
- Right terms are also given for the sets with at least one detectable term.
- "No harm of that size" is said only if the 80% interval stays below the amount; otherwise open.
- Halves A and B, the four s, the median as target, absolute error, extrapolation and side 2 are described, without a mark. Side 2 has only 39 sets and will hardly decide anything.
- Side 1 is a stress case: how often lognormal noise is true in real data is not known from it. Nothing is adopted by it.

**Generator tested** on rehearsal seeds 843,900-843,959 (never counted): every true equation is graded right (60 of 60); one exponent + .2 (exp: one coefficient x 1.5) and one factor missing are graded wrong (28 of 28 each); the form an exp output prints is right (28 of 28). A first draft gave only linear laws in half A, because even seeds always met the same cell of the family; corrected before the block was fixed. Of the counted block only counts of types and detectable terms were looked at:

Counter({('AL', 0.2): 13, ('AM', 0.2): 13, ('AL', 0.4): 13, ('Bexp', 0.2): 12, ('AL', 0.05): 12, ('AM', 0.05): 12, ('AL', 0.1): 12, ('Bexp', 0.4): 11, ('AM', 0.4): 10, ('Bpower', 0.05): 10, ('AM', 0.1): 10, ('Bproduct', 0.2): 9, ('Bpower', 0.1): 9, ('Bexp', 0.1): 9, ('Bproduct', 0.05): 8, ('Bproduct', 0.4): 8, ('Bpower', 0.4): 7, ('Bproduct', 0.1): 6, ('Bexp', 0.05): 6, ('Bpower', 0.2): 5, ('AN', 0.4): 3, ('AN', 0.1): 2})
detectable terms 438 of 1198 | median N, p 181.5 96.0

**After the auditor's reading (before any fit):** inner seeds of half A are 844,000 + i, reserved for this, not 10^9 + i, so half A was drawn again; the correction exp(v / 2) in the mark. Test with the true law in place of a fit, 80 rehearsal sets (`logn_run.py check`): error against the mean as printed .0001 / .0005 / .007 / .091 at s = .05 / .1 / .2 / .4, corrected .0000 / .0000 / .0004 / .0014; largest single value .008.

**Restart (nothing graded):** the first start measured a host factor of 4.57 because another job of mine ran beside it, so its fits would have had about 2.5 times the planned time. Stopped after a few fits, rows discarded without grading, started again on the idle host.

## Result (239 fits, none failed; host factor 1.17 before, 1.80 after, so late fits got less time, both arms alike)

- **Both marks met: normal noise only does harm where lognormal noise is true.** Right terms .745 -> .480 (-.265, 80% .221 to .309; sets with a detectable term .727 -> .436); squared error against the mean .193 -> .247 (+.053, .041 to .068).
- The harm in terms is almost all in half B, multiplicative laws: .790 -> .310. In half A, the family's additive laws, it is +.049 (80% +.006 to +.095), and +.027 (-.020 to +.078) on the sets with a detectable term: open. The error rises in both halves (+.024, +.082).
- It grows with s in error (+.001, +.011, +.041, +.149 at s = .05, .1, .2, .4); in terms it is large at every s (.18 to .31).
- As printed, target mean: +.041 on all, +.003 (-.010 to +.016) in half A. The auditor's correction matters there.
- **The choice by evidence finds the noise:** lognormal chosen in 178 of 200 sets where it is true (100 of 100 in half B), in 1 of 39 where normal is true. On those 39 the choice costs nothing (right terms the same, error the same to three digits).
- Half B is not only about noise: with normal noise the exp output is still available, but a power law must then be found under the wrong weighting. A stress case by design; how often such data occur in practice is not known from it.
- With the real sets: +.066 on 31 new ones (a lead), nothing on 19 older ones, clear harm here. **No case for normal noise only.**

239 sets, failed 0

| sets | n | lognormal chosen | measure | now | normal only | harm of normal only | 80% | 95% |
|---|---|---|---|---|---|---|---|---|
| lognormal is true | 165 | 147 | right terms, sets with a detectable term | 0.727 | 0.436 | +0.290 | +0.242 to +0.340 | +0.217 to +0.367 |
| lognormal is true | 200 | 178 | right terms | 0.745 | 0.480 | +0.265 | +0.221 to +0.309 | +0.200 to +0.333 |
| lognormal is true | 200 | 178 | MARK: squared error against the mean, lognormal answer x exp(v / 2) | 0.193 | 0.247 | +0.053 | +0.041 to +0.068 | +0.035 to +0.078 |
| lognormal is true | 200 | 178 | as printed: squared error, target mean | 0.205 | 0.247 | +0.041 | +0.029 to +0.057 | +0.022 to +0.066 |
| lognormal is true | 200 | 178 | as printed: squared error, target median | 0.193 | 0.263 | +0.070 | +0.056 to +0.087 | +0.049 to +0.097 |
| lognormal is true | 200 | 178 | as printed: absolute error, target mean | 0.292 | 0.338 | +0.046 | +0.035 to +0.059 | +0.029 to +0.067 |
| lognormal is true | 200 | 178 | as printed: absolute error, target median | 0.273 | 0.352 | +0.078 | +0.067 to +0.092 | +0.062 to +0.100 |
| lognormal is true | 200 | 178 | extrapolation: squared error against the mean, x exp(v / 2) | 0.303 | 0.461 | +0.158 | +0.130 to +0.188 | +0.117 to +0.205 |
| - half A, the family's laws | 71 | 53 | right terms, sets with a detectable term | 0.620 | 0.592 | +0.027 | -0.020 to +0.078 | -0.048 to +0.110 |
| - half A, the family's laws | 100 | 78 | right terms | 0.700 | 0.650 | +0.049 | +0.006 to +0.095 | -0.018 to +0.122 |
| - half A, the family's laws | 100 | 78 | MARK: squared error against the mean, lognormal answer x exp(v / 2) | 0.365 | 0.390 | +0.024 | +0.012 to +0.037 | +0.006 to +0.045 |
| - half A, the family's laws | 100 | 78 | as printed: squared error, target mean | 0.386 | 0.390 | +0.003 | -0.010 to +0.016 | -0.017 to +0.024 |
| - half A, the family's laws | 100 | 78 | as printed: squared error, target median | 0.365 | 0.411 | +0.045 | +0.030 to +0.064 | +0.024 to +0.076 |
| - half A, the family's laws | 100 | 78 | as printed: absolute error, target mean | 0.510 | 0.509 | -0.000 | -0.012 to +0.010 | -0.018 to +0.016 |
| - half A, the family's laws | 100 | 78 | as printed: absolute error, target median | 0.489 | 0.528 | +0.039 | +0.028 to +0.051 | +0.023 to +0.059 |
| - half B, multiplicative laws | 94 | 94 | right terms, sets with a detectable term | 0.809 | 0.319 | +0.489 | +0.423 to +0.555 | +0.388 to +0.590 |
| - half B, multiplicative laws | 100 | 100 | right terms | 0.790 | 0.310 | +0.480 | +0.416 to +0.544 | +0.384 to +0.578 |
| - half B, multiplicative laws | 100 | 100 | MARK: squared error against the mean, lognormal answer x exp(v / 2) | 0.020 | 0.104 | +0.082 | +0.062 to +0.109 | +0.053 to +0.126 |
| - half B, multiplicative laws | 100 | 100 | as printed: squared error, target mean | 0.023 | 0.104 | +0.079 | +0.058 to +0.106 | +0.050 to +0.123 |
| - half B, multiplicative laws | 100 | 100 | as printed: squared error, target median | 0.020 | 0.115 | +0.093 | +0.071 to +0.122 | +0.061 to +0.140 |
| - half B, multiplicative laws | 100 | 100 | as printed: absolute error, target mean | 0.074 | 0.167 | +0.092 | +0.075 to +0.114 | +0.067 to +0.128 |
| - half B, multiplicative laws | 100 | 100 | as printed: absolute error, target median | 0.057 | 0.176 | +0.118 | +0.099 to +0.140 | +0.091 to +0.154 |
| - s = 0.05 | 48 | 40 | right terms, sets with a detectable term | 0.854 | 0.667 | +0.183 | +0.119 to +0.262 | +0.091 to +0.309 |
| - s = 0.05 | 48 | 40 | right terms | 0.854 | 0.667 | +0.183 | +0.119 to +0.262 | +0.091 to +0.309 |
| - s = 0.05 | 48 | 40 | MARK: squared error against the mean, lognormal answer x exp(v / 2) | 0.023 | 0.024 | +0.001 | +0.001 to +0.002 | +0.001 to +0.002 |
| - s = 0.05 | 48 | 40 | as printed: squared error, target mean | 0.023 | 0.024 | +0.001 | +0.001 to +0.002 | +0.000 to +0.002 |
| - s = 0.05 | 48 | 40 | as printed: squared error, target median | 0.023 | 0.024 | +0.001 | +0.001 to +0.002 | +0.001 to +0.002 |
| - s = 0.05 | 48 | 40 | as printed: absolute error, target mean | 0.075 | 0.085 | +0.010 | +0.008 to +0.013 | +0.007 to +0.015 |
| - s = 0.05 | 48 | 40 | as printed: absolute error, target median | 0.075 | 0.086 | +0.011 | +0.009 to +0.014 | +0.007 to +0.015 |
| - s = 0.1 | 47 | 38 | right terms, sets with a detectable term | 0.702 | 0.383 | +0.316 | +0.234 to +0.408 | +0.195 to +0.458 |
| - s = 0.1 | 48 | 39 | right terms | 0.708 | 0.396 | +0.310 | +0.228 to +0.399 | +0.190 to +0.449 |
| - s = 0.1 | 48 | 39 | MARK: squared error against the mean, lognormal answer x exp(v / 2) | 0.119 | 0.130 | +0.011 | +0.006 to +0.019 | +0.005 to +0.024 |
| - s = 0.1 | 48 | 39 | as printed: squared error, target mean | 0.120 | 0.130 | +0.010 | +0.005 to +0.017 | +0.003 to +0.023 |
| - s = 0.1 | 48 | 39 | as printed: squared error, target median | 0.119 | 0.131 | +0.011 | +0.006 to +0.019 | +0.005 to +0.024 |
| - s = 0.1 | 48 | 39 | as printed: absolute error, target mean | 0.209 | 0.233 | +0.025 | +0.015 to +0.034 | +0.008 to +0.040 |
| - s = 0.1 | 48 | 39 | as printed: absolute error, target median | 0.202 | 0.237 | +0.034 | +0.026 to +0.043 | +0.023 to +0.049 |
| - s = 0.2 | 43 | 42 | right terms, sets with a detectable term | 0.721 | 0.419 | +0.303 | +0.187 to +0.417 | +0.124 to +0.476 |
| - s = 0.2 | 52 | 48 | right terms | 0.750 | 0.500 | +0.249 | +0.154 to +0.347 | +0.101 to +0.400 |
| - s = 0.2 | 52 | 48 | MARK: squared error against the mean, lognormal answer x exp(v / 2) | 0.228 | 0.273 | +0.041 | +0.024 to +0.072 | +0.018 to +0.097 |
| - s = 0.2 | 52 | 48 | as printed: squared error, target mean | 0.230 | 0.273 | +0.039 | +0.022 to +0.069 | +0.016 to +0.095 |
| - s = 0.2 | 52 | 48 | as printed: squared error, target median | 0.227 | 0.281 | +0.050 | +0.033 to +0.080 | +0.027 to +0.105 |
| - s = 0.2 | 52 | 48 | as printed: absolute error, target mean | 0.329 | 0.378 | +0.048 | +0.036 to +0.062 | +0.030 to +0.071 |
| - s = 0.2 | 52 | 48 | as printed: absolute error, target median | 0.322 | 0.386 | +0.064 | +0.052 to +0.077 | +0.047 to +0.084 |
| - s = 0.4 | 27 | 27 | right terms, sets with a detectable term | 0.556 | 0.148 | +0.405 | +0.289 to +0.530 | +0.233 to +0.594 |
| - s = 0.4 | 52 | 51 | right terms | 0.673 | 0.365 | +0.306 | +0.220 to +0.397 | +0.177 to +0.446 |
| - s = 0.4 | 52 | 51 | MARK: squared error against the mean, lognormal answer x exp(v / 2) | 0.382 | 0.533 | +0.149 | +0.112 to +0.193 | +0.094 to +0.220 |
| - s = 0.4 | 52 | 51 | as printed: squared error, target mean | 0.426 | 0.533 | +0.106 | +0.064 to +0.153 | +0.043 to +0.183 |
| - s = 0.4 | 52 | 51 | as printed: squared error, target median | 0.383 | 0.589 | +0.205 | +0.162 to +0.253 | +0.141 to +0.280 |
| - s = 0.4 | 52 | 51 | as printed: absolute error, target mean | 0.530 | 0.628 | +0.097 | +0.058 to +0.140 | +0.038 to +0.166 |
| - s = 0.4 | 52 | 51 | as printed: absolute error, target median | 0.473 | 0.671 | +0.196 | +0.161 to +0.235 | +0.144 to +0.258 |
| normal is true, y > 0 | 38 | 1 | right terms, sets with a detectable term | 0.711 | 0.711 | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 |
| normal is true, y > 0 | 39 | 1 | right terms | 0.718 | 0.718 | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 |
| normal is true, y > 0 | 39 | 1 | MARK: squared error against the mean, lognormal answer x exp(v / 2) | 0.079 | 0.079 | -0.000 | -0.000 to -0.000 | -0.000 to -0.000 |
| normal is true, y > 0 | 39 | 1 | as printed: squared error, target mean | 0.079 | 0.079 | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 |
| normal is true, y > 0 | 39 | 1 | as printed: squared error, target median | 0.079 | 0.079 | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 |
| normal is true, y > 0 | 39 | 1 | as printed: absolute error, target mean | 0.178 | 0.178 | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 |
| normal is true, y > 0 | 39 | 1 | as printed: absolute error, target median | 0.178 | 0.178 | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 |
| normal is true, y > 0 | 39 | 1 | extrapolation: squared error against the mean, x exp(v / 2) | 0.364 | 0.363 | -0.001 | -0.003 to -0.000 | -0.005 to -0.000 |

## Added after the auditor's recount (grid-audit, audit/logn_check.py, notes/family_plan.md)

All grades equal, errors to 3e-16, both marks met. Three points to be quoted together with the overall number:
1. **The overall harm in terms hides two very different halves.** Multiplicative laws: 79 -> 31 of 100 right. The family's additive laws: 70 -> 65, 80% interval +.4 to +9.6 points.
2. **The host factor rose by 54% during the run (1.17 to 1.80), above the project's limit of 20%.** Accepted by the auditor because both arms come from the same fit and both halves of the run show the same harm (26.5 and 25.5 points).
3. Where normal noise is true: 28 of 39 right in both arms, lognormal chosen once.
