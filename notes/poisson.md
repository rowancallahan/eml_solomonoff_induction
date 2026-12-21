# Poisson count suite (graph-v2, noise='poisson')

`bench_poisson.py` (data in `results/poisson.jsonl`, one row per run, 48 runs). y ~ Poisson(f(x)), x ~ U(0, hi)^p, p = 3 (50 for sp50*), N in {100, 1000}, 3 seeds, held-out test of the same size, OMP threads = 1, 4 processes.
Truths: exp1 = exp(.5+.8x1); exp2 = exp(.3+.6x1-.5x2); inter = exp(.5+.5x1x2); mm = 8x1/(1+x1); hill2 = 10x1^2/(1+x1^2); linoff = 2+3x1; sp50a = exp(.5+.8x1-.6x2+.5x3); sp50b = exp(.3+.7x8+.6x22-.8x39) (p = 50, 3 active).
Fits: graph_eml `fit1(noise='poisson')` (generating noise). **Domain rule**: every y is an integer, so the rule picks Poisson with no comparison, i.e. the same run; there is no separate column (asserted in the driver).
Baselines: statsmodels Poisson GLM on the true input columns (log link; identity link for linoff; for mm/hill2 the only GLM column is x1 so it is misspecified); a parametric-MLE oracle (true functional form, constants by Nelder-Mead from the truth, test deviance); sklearn PoissonRegressor (L2, 5-fold CV over 8 alphas) on all inputs.
"exact" = MAP structure refit to the noiseless mean matches to 1e-6, no vanishing roots/constants (`bench_unified.check`, same criterion as the other suites).
Table: median over seeds of (test mean Poisson deviance - deviance of the true mean on the same test set); 0 = perfect.

| truth | N | exact (of 3) | EML | GLM oracle | param-MLE oracle | sklearn | EML secs | sklearn secs |
|---|---|---|---|---|---|---|---|---|
| exp1 | 100 | 1 | 0.087 | 0.030 | 0.030 | 0.076 | 10 | 0.1 |
| exp1 | 1000 | 2 | 0.002 | 0.002 | 0.002 | 0.002 | 23 | 0.1 |
| exp2 | 100 | 1 | 0.055 | 0.033 | 0.033 | 0.052 | 11 | 0.1 |
| exp2 | 1000 | 2 | 0.002 | 0.002 | 0.002 | 0.004 | 27 | 0.1 |
| inter | 100 | 1 | 0.024 | 0.007 | 0.007 | 0.032 | 11 | 0.1 |
| inter | 1000 | 3 | 0.001 | 0.001 | 0.001 | 0.079 | 25 | 0.1 |
| mm | 100 | 0 | 0.159 | 0.281 | 0.033 | 0.257 | 10 | 0.1 |
| mm | 1000 | 0 | 0.005 | 0.200 | -0.001 | 0.202 | 23 | 0.1 |
| hill2 | 100 | 0 | 0.063 | 0.746 | -0.001 | 0.764 | 11 | 0.1 |
| hill2 | 1000 | 1 | 0.006 | 0.718 | 0.002 | 0.717 | 28 | 0.1 |
| linoff | 100 | 3 | 0.001 | 0.001 | 0.001 | 0.055 | 11 | 0.1 |
| linoff | 1000 | 3 | 0.003 | 0.003 | 0.003 | 0.016 | 23 | 0.1 |
| sp50a | 100 | 0 | 0.227 | 0.012 | 0.012 | 0.461 | 14 | 0.4 |
| sp50a | 1000 | 2 | 0.004 | 0.003 | 0.003 | 0.034 | 40 | 0.2 |
| sp50b | 100 | 0 | 0.439 | -0.003 | -0.003 | 0.335 | 12 | 0.4 |
| sp50b | 1000 | 3 | 0.007 | 0.007 | 0.007 | 0.065 | 36 | 0.2 |

Exact recovery overall: 22 of 48 runs (N = 100: 7/24; N = 1000: 15/24).

## Verdict
- Where a GLM is the right model (exp*, inter, linoff, sp50*) EML matches the oracle GLM at N = 1000 and beats sklearn (L2 does not select; it is 5-15x worse on inter/linoff/sp50 at N = 1000). It does **not** match the oracle at N = 100: deviance excess 2-3x the oracle on exp1/exp2/inter, and 20-40x on sp50a/b (0.23 / 0.44 vs 0.01), where sklearn is also bad (0.46 / 0.34) but the oracle knows the 3 inputs. At N = 100, p = 50 it never recovers the structure (0/6).
- Where no GLM fits (mm, hill2) EML test deviance is close to the parametric-MLE oracle at N = 1000 (0.005, 0.006) and 30-100x better than GLM / sklearn. But it never recovers mm exactly (0/6) and hill2 only 1/6: found forms are approximations (`ln(c + x1)`, `inv(exp(x1))`, `exp: ln(x1)`, `exp: inv(x1)`).
- Failures by type (see `eml_key` in the jsonl): at low N the model prefers a shorter wrong structure (exp1: identity `x1` instead of `exp: x1` in 2/3 seeds at N = 100; `sq(x1)` once at N = 1000; inter: `mul(x1,x2)` without exp 2/3; sp50b: single `x39` 2/3); wrong extras at N = 1000 (sp50a: `exp(x2)+x1+x3`; exp2: `exp: sub(x1,x2)` = a log-link with one coefficient, not two).
- hill2: 5 runs predicted mu < 1e-3 on the test set (`exp: inv(x1)` blows up near x = 0; min mu 1e-224). Deviance floors mu at 1e-6, so the *mean* deviance of those runs is huge (not shown; medians are used). The model has no positivity guard in top = 0 forms; top = 1 gives mu > 0 but can still be ~0.
- Time: 10-14 s per fit at N = 100, 23-40 s at N = 1000 (sklearn 0.1-0.4 s incl. CV). 70x-300x slower than the baselines.
- Not run: negative binomial / overdispersion; other seeds beyond 3 (n = 3 per cell, so the exact counts are rough).
