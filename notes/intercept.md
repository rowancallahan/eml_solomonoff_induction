# Intercept yes or no (trial, branch noise-intercept, `ICEPT=1`, default off, not merged)
What it is: a test on the REPORTED equation, not part of the search prior. The search, the masses and logZ keep the flat intercept and are untouched.
`Model.icept(st)` (8 lines): Bayes factor between the reported state with and without intercept, the constant as an ordinary column of the g-prior, g = N, response not centred:
evidence of d reals = (1 + g)^(-d/2) ((1 + g rss / z'z) / (1 + g))^(-N/2). The intercept goes when N/2 [log(1 + N rss0 / z'z) - log(1 + N rss1 / z'z)] <= log(1 + N) / 2 (about t^2 <= log N).
Equal prior odds; a tie goes to no intercept. The no-intercept fit refits the inner constants.
What is lost: not invariant to shifting y (0 must mean something); a different prior on the intercept than the search uses. Normal noise: exact. Lognormal with additive output: same formula on log y,
a Laplace approximation. exp output (the constant is the scale) and Poisson: not tested, intercept kept.

## Trial (icept_test.py, icept_report.py, results/icept_test.jsonl): development data only
classic seeds 0-2 (240) and sim_rand seeds 20000-20099 (100). One fit per data set, both answers scored, so exactly paired. 314 ok; 24 random draws timed out and 2 crashed in the fit itself
(before the test; they are out of both arms). 182 of the 314 are eligible (additive output, normal or lognormal); the other 132 are unchanged by construction.
| | n | right, free -> test | intercept reported | MSE in range (median) | MAE in range | MSE extrap. | MAE extrap. |
|---|---|---|---|---|---|---|---|
| all ok | 314 | 246 -> 244 | 314 -> 209 | 2.61e-5 -> 2.10e-5 | .00563 -> .00479 | 3.27e-5 -> 3.05e-5 | .00571 -> .00559 |
| eligible | 182 | 150 -> 148 | 182 -> 77 | 2.22e-5 -> 1.18e-5 | .00532 -> .00410 | 2.70e-5 -> 2.18e-5 | .00547 -> .00476 |
| classic | 240 | 209 -> 209 | 240 -> 146 | 1.43e-5 -> 9.96e-6 | .00405 -> .00342 | 1.92e-5 -> 1.50e-5 | .00439 -> .00375 |
| random | 74 | 37 -> 35 | 74 -> 63 | 9.14e-4 -> 8.25e-4 | .0304 -> .0281 | 4.87e-3 -> 4.39e-3 | .0732 -> .0598 |
| right eq., truth WITHOUT intercept | 93 | 93 -> 93 | 93 -> 0 | 1.12e-5 -> 4.94e-6 | .00325 -> .00229 | 7.17e-6 -> 4.28e-6 | .00278 -> .00218 |
| ... fitted normal | 73 | 73 -> 73 | 73 -> 0 | 1.12e-5 -> 3.69e-6 | .00325 -> .00208 | 6.77e-6 -> 3.92e-6 | .00263 -> .00216 |
| ... fitted lognormal | 20 | 20 -> 20 | 20 -> 0 | 1.17e-5 -> 6.54e-6 | .00342 -> .00286 | 1.08e-5 -> 5.15e-6 | .00329 -> .00229 |
| right eq., truth WITH intercept | 57 | 57 -> 55 | 57 -> 52 | 2.45e-5 -> 2.25e-5 | .00611 -> .00609 | 9.47e-5 -> 9.47e-5 | .00986 -> .00986 |
| eligible, free answer not right | 32 | 0 -> 0 | 32 -> 25 | 1.70e-3 -> 1.70e-3 | .0402 -> .0402 | .0273 -> .0273 | .159 -> .159 |
Errors are relative to the median predictor. Means: truth without intercept, MSE in range 1.67e-4 -> 2.47e-5, extrapolation 4.21e-4 -> 1.62e-4; truth with intercept, in range 2.10e-3 -> 2.11e-3,
extrapolation 5.80e-3 -> 5.85e-3 (one run, below).
- Truth without intercept, right equation: the superfluous intercept is gone in 93 of 93. Median ratio free / test: MSE in range 1.84, MAE in range 1.41 (about sqrt 2: one free parameter fewer),
  MSE extrapolation 1.27, MAE extrapolation 1.10. Better / worse: MSE in range 81 / 12, extrapolation 62 / 31.
- Truth with intercept: dropped in 5 of 57. Three are the logistic 10 / (1 + 9 exp(-x)) (|t| .5 to 1.1): there the fitted form can absorb the constant, the answer stays right and the error falls.
  The two real losses are random draws with a small true intercept, |t| 2.5 and 2.2 (seeds 20004, 20063): right -> not right. MSE in extrapolation x 64 for the first (2.3e-4 -> 1.5e-2),
  x .66 for the second (its fitted intercept, 1.20, was far from the true .52). No intercept with |t| >= 3 was dropped (26 runs, smallest 4.9).
  So at |t| of 2 to 3: 2 of 2 dropped, cost in extrapolation between x .66 and x 64. Two runs are not a rate.
- Against the fixed mark: right NOT lower: FAILED, 246 -> 244 (classic 209 -> 209, random 37 -> 35). MSE not higher: holds for every median; the mean on truths with an intercept rises by 1%
  through seed 20004. At least half of the superfluous intercepts gone: 93 of 93. By the rule as fixed, the trial does not pass.
- Why the two losses are not removable inside this rule: the threshold is t^2 = log(1 + N), |t| about 2.3 at N = 200 and 2.6 at N = 1000; a true intercept that small is dropped by any
  Bayes factor with a unit-information prior. Not tuned after seeing this.
