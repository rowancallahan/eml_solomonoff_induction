# Stress test: data that do not match the prior

Base: `bench_linreg.sim` (unedited), regimes `p100` (N=2000, k=5) and `p500_n50` (N=50, k=5), 5 seeds, one perturbation at a time (`stress.py`, ~40 lines in `make`).
Methods: **v2** = graph-v2 `bench_unified.fit1` (normal noise, 2 chains, origin/graph-v2 fa6b1a6); **glin** = origin/graph-linear `linreg_mcmc.Lin` sampler (T=200 / 8000 steps as in its own bench; its `graph_eml.py` kept in `lin/`);
**ss** = `baselines_fm.spike_slab` (PIP>.5); **susie** = `baselines_fm.susie` (PIP>.5); **lasso** = LassoCV(5-fold). baselines_fm.py, bench_unified.py, graph_eml.py are unedited copies.
Reproduce: `python stress.py > results/stress.jsonl; python stress_table.py` (4 procs, ~1.5 h). Raw rows: `results/stress.jsonl`.

Definitions. Truth = the 5 large inputs (4 when one is omitted). *exact* = all of them selected, nothing else (for v2 / glin any non-leaf root counts as a false positive).
*FP* = mean selected non-true inputs + non-leaf roots. *test R2* is against the perturbed-noise test response (no outliers in test; lognormal: against the lognormal y, so it is dominated by heavy tails).
*90% cov* = fraction of true inputs that were selected whose 90% interval (v2: Laplace/Gauss-Newton se at the MAP structure; glin: g-prior OLS posterior sd on the sampled support) contains the true coefficient; (n) = number of intervals.
ss / susie / lasso return no intervals in baselines_fm.py, so no coverage. Perturbations: t(3) noise (unit variance); heteroscedastic sd ∝ |mean|; 5% outliers of ±5 sd(f); dense: all coefs += N(0,.05²);
block-AR(1) correlation within blocks of 10 columns; first true input dropped from X; `nonelem`: + 2 tanh(x_a) + |x_b| on two non-true inputs; lognormal: y = exp(standardised linear predictor + .1 z), fit as Normal.


### p100

| perturbation | method | n | exact | mean FP (+other roots) | test R2 | 90% cov | s/run |
|---|---|---|---|---|---|---|---|
| none | v2 | 5 | 5/5 | 0.0 | 0.990 | 0.88 (25) | 33 |
| none | glin | 5 | 5/5 | 0.0 | 0.990 | 0.92 (25) | 0 |
| none | ss | 5 | 5/5 | 0.0 | 0.990 | - | 17 |
| none | susie | 5 | 4/5 | 0.2 | 0.990 | - | 0 |
| none | lasso | 5 | 0/5 | 11.6 | 0.990 | - | 0 |
| t3 | v2 | 5 | 5/5 | 0.0 | 0.991 | 0.92 (25) | 44 |
| t3 | glin | 5 | 5/5 | 0.0 | 0.991 | 0.92 (25) | 0 |
| t3 | ss | 5 | 5/5 | 0.0 | 0.991 | - | 13 |
| t3 | susie | 5 | 5/5 | 0.0 | 0.991 | - | 0 |
| t3 | lasso | 5 | 0/5 | 8.4 | 0.991 | - | 0 |
| hetero | v2 | 5 | 4/5 | 0.2 | 0.990 | 0.84 (25) | 41 |
| hetero | glin | 5 | 5/5 | 0.0 | 0.990 | 0.88 (25) | 0 |
| hetero | ss | 5 | 5/5 | 0.0 | 0.990 | - | 10 |
| hetero | susie | 5 | 5/5 | 0.0 | 0.990 | - | 0 |
| hetero | lasso | 5 | 0/5 | 12.6 | 0.990 | - | 0 |
| outliers | v2 | 5 | 5/5 | 0.0 | 0.988 | 1.00 (25) | 42 |
| outliers | glin | 5 | 5/5 | 0.0 | 0.988 | 1.00 (25) | 0 |
| outliers | ss | 5 | 5/5 | 0.0 | 0.987 | - | 11 |
| outliers | susie | 5 | 5/5 | 0.0 | 0.988 | - | 0 |
| outliers | lasso | 5 | 0/5 | 11.2 | 0.980 | - | 0 |
| dense | v2 | 5 | 0/5 | 53.4 | 0.988 | 0.88 (25) | 67 |
| dense | glin | 5 | 0/5 | 54.4 | 0.988 | 0.88 (25) | 5 |
| dense | ss | 5 | 0/5 | 58.8 | 0.989 | - | 40 |
| dense | susie | 5 | 0/5 | 4.8 | 0.972 | - | 0 |
| dense | lasso | 5 | 0/5 | 92.4 | 0.989 | - | 0 |
| rho.95 | v2 | 5 | 5/5 | 0.0 | 0.990 | 0.92 (25) | 37 |
| rho.95 | glin | 5 | 5/5 | 0.0 | 0.990 | 0.96 (25) | 0 |
| rho.95 | ss | 5 | 5/5 | 0.0 | 0.990 | - | 15 |
| rho.95 | susie | 5 | 4/5 | 0.2 | 0.990 | - | 0 |
| rho.95 | lasso | 5 | 0/5 | 19.4 | 0.990 | - | 0 |
| rho.99 | v2 | 5 | 5/5 | 0.0 | 0.990 | 0.92 (25) | 38 |
| rho.99 | glin | 5 | 5/5 | 0.0 | 0.990 | 0.96 (25) | 0 |
| rho.99 | ss | 5 | 1/5 | 2.0 | 0.985 | - | 23 |
| rho.99 | susie | 5 | 5/5 | 0.0 | 0.990 | - | 0 |
| rho.99 | lasso | 5 | 0/5 | 17.4 | 0.990 | - | 0 |
| omit | v2 | 5 | 5/5 | 0.0 | 0.774 | 0.90 (20) | 38 |
| omit | glin | 5 | 5/5 | 0.0 | 0.774 | 0.90 (20) | 0 |
| omit | ss | 5 | 5/5 | 0.0 | 0.774 | - | 13 |
| omit | susie | 5 | 5/5 | 0.0 | 0.774 | - | 0 |
| omit | lasso | 5 | 0/5 | 4.2 | 0.771 | - | 0 |
| nonelem | v2 | 5 | 0/5 | 8.0 | 0.982 | 0.84 (25) | 92 |
| nonelem | glin | 5 | 0/5 | 1.0 | 0.944 | 0.92 (25) | 0 |
| nonelem | ss | 5 | 0/5 | 1.0 | 0.944 | - | 11 |
| nonelem | susie | 5 | 0/5 | 1.6 | 0.944 | - | 0 |
| nonelem | lasso | 5 | 0/5 | 19.2 | 0.943 | - | 0 |
| lognormal | v2 | 5 | 0/5 | 15.2 | 0.979 | - | 328 |
| lognormal | glin | 5 | 0/5 | 9.4 | 0.760 | - | 0 |
| lognormal | ss | 5 | 5/5 | 0.0 | 0.568 | - | 9 |
| lognormal | susie | 5 | 5/5 | 0.0 | 0.568 | - | 0 |
| lognormal | lasso | 5 | 0/5 | 7.4 | 0.571 | - | 0 |

### p500_n50

| perturbation | method | n | exact | mean FP (+other roots) | test R2 | 90% cov | s/run |
|---|---|---|---|---|---|---|---|
| none | v2 | 5 | 5/5 | 0.0 | 0.989 | 0.96 (25) | 15 |
| none | glin | 5 | 5/5 | 0.0 | 0.989 | 0.96 (25) | 31 |
| none | ss | 5 | 5/5 | 0.0 | 0.989 | - | 10 |
| none | susie | 5 | 0/5 | 3.0 | 0.989 | - | 0 |
| none | lasso | 5 | 0/5 | 25.8 | 0.979 | - | 0 |
| t3 | v2 | 5 | 5/5 | 0.0 | 0.989 | 0.92 (25) | 18 |
| t3 | glin | 5 | 5/5 | 0.0 | 0.988 | 0.92 (25) | 37 |
| t3 | ss | 5 | 5/5 | 0.0 | 0.989 | - | 7 |
| t3 | susie | 5 | 0/5 | 3.8 | 0.988 | - | 0 |
| t3 | lasso | 5 | 0/5 | 28.4 | 0.971 | - | 0 |
| hetero | v2 | 5 | 5/5 | 0.0 | 0.988 | 0.72 (25) | 16 |
| hetero | glin | 5 | 4/5 | 0.2 | 0.988 | 0.76 (25) | 34 |
| hetero | ss | 5 | 5/5 | 0.0 | 0.988 | - | 6 |
| hetero | susie | 5 | 0/5 | 3.4 | 0.988 | - | 0 |
| hetero | lasso | 5 | 0/5 | 27.6 | 0.976 | - | 0 |
| outliers | v2 | 5 | 1/5 | 0.0 | 0.180 | 1.00 (5) | 11 |
| outliers | glin | 5 | 1/5 | 0.4 | -0.069 | 0.86 (7) | 19 |
| outliers | ss | 5 | 1/5 | 0.0 | 0.157 | - | 6 |
| outliers | susie | 5 | 0/5 | 3.4 | 0.020 | - | 0 |
| outliers | lasso | 5 | 0/5 | 14.0 | 0.285 | - | 0 |
| dense | v2 | 5 | 1/5 | 0.0 | 0.546 | 1.00 (12) | 10 |
| dense | glin | 5 | 1/5 | 0.0 | 0.735 | 1.00 (17) | 29 |
| dense | ss | 5 | 1/5 | 0.0 | 0.736 | - | 6 |
| dense | susie | 5 | 0/5 | 4.0 | 0.777 | - | 0 |
| dense | lasso | 5 | 0/5 | 26.0 | 0.706 | - | 0 |
| rho.95 | v2 | 5 | 5/5 | 0.0 | 0.989 | 0.92 (25) | 17 |
| rho.95 | glin | 5 | 5/5 | 0.0 | 0.988 | 0.68 (25) | 39 |
| rho.95 | ss | 5 | 2/5 | 1.4 | 0.963 | - | 7 |
| rho.95 | susie | 5 | 2/5 | 2.2 | 0.935 | - | 0 |
| rho.95 | lasso | 5 | 0/5 | 32.0 | 0.976 | - | 0 |
| rho.99 | v2 | 5 | 5/5 | 0.0 | 0.990 | 0.92 (25) | 16 |
| rho.99 | glin | 5 | 3/5 | 0.6 | 0.989 | 0.71 (24) | 39 |
| rho.99 | ss | 5 | 0/5 | 3.8 | 0.968 | - | 6 |
| rho.99 | susie | 5 | 3/5 | 1.0 | 0.986 | - | 0 |
| rho.99 | lasso | 5 | 0/5 | 19.6 | 0.983 | - | 0 |
| omit | v2 | 5 | 0/5 | 0.0 | 0.343 | 0.71 (7) | 11 |
| omit | glin | 5 | 0/5 | 0.2 | 0.579 | 1.00 (12) | 26 |
| omit | ss | 5 | 1/5 | 0.2 | 0.550 | - | 9 |
| omit | susie | 5 | 0/5 | 3.2 | 0.575 | - | 0 |
| omit | lasso | 5 | 0/5 | 17.4 | 0.478 | - | 0 |
| nonelem | v2 | 5 | 0/5 | 1.0 | 0.932 | 0.88 (24) | 14 |
| nonelem | glin | 5 | 0/5 | 1.0 | 0.933 | 0.92 (25) | 43 |
| nonelem | ss | 5 | 0/5 | 1.0 | 0.934 | - | 7 |
| nonelem | susie | 5 | 0/5 | 4.8 | 0.797 | - | 0 |
| nonelem | lasso | 5 | 0/5 | 30.2 | 0.859 | - | 0 |
| lognormal | v2 | 5 | 2/5 | 0.8 | 0.224 | - | 12 |
| lognormal | glin | 5 | 0/5 | 0.2 | -0.124 | - | 19 |
| lognormal | ss | 5 | 0/5 | 0.0 | 0.019 | - | 6 |
| lognormal | susie | 5 | 1/5 | 2.0 | 0.111 | - | 0 |
| lognormal | lasso | 5 | 0/5 | 22.0 | 0.092 | - | 0 |

**Note on the dense and nonelem cells:** exact = 0 by construction for every method (dense: the small effects are not in the "true" 5-input support; nonelem: the truth has two non-linear terms that no linear root list can match), so read test R2 and FP for those rows, not the exact column.

## Domain rule (v2rule: y > 0 -> fit Normal and LogNormal, keep higher logZ; y <= 0 -> Normal only)

`python stress.py v2rule lognormal,none,outliers` and `... v2rule none+pos,outliers+pos` (`+pos` = clean / outlier data with y and y_test shifted by one constant so y > 0; Normal truth unchanged). Rows: `results/stress_rule*.jsonl`. secs = both fits.
y <= 0 occurs in `none` and `outliers` (min y -3 to -27; f has intercept 1 and sd ~ 3-6), so the rule never ran there and chose Normal trivially; the `+pos` cells are the real check that it does not switch to LogNormal on Normal data.

| cell | regime | exact | FP+other | test R2 | family chosen (5 seeds) | s/run |
|---|---|---|---|---|---|---|
| lognormal | p100 | 5/5 | 0.0 | .982 | lognormal 5 | 345 |
| lognormal | p500_n50 | 5/5 | 0.0 | .981 | lognormal 5 | 25 |
| none (y<=0, Normal only) | p100 | 5/5 | 0.0 | .990 | normal 5 | 31 |
| none (y<=0, Normal only) | p500_n50 | 5/5 | 0.0 | .989 | normal 5 | 14 |
| outliers (y<=0, Normal only) | p100 | 5/5 | 0.0 | .988 | normal 5 | 38 |
| outliers (y<=0, Normal only) | p500_n50 | 1/5 | 0.0 | .180 | normal 5 | 10 |
| none+pos | p100 | 5/5 | 0.0 | .990 | normal 5 | 109 |
| none+pos | p500_n50 | 5/5 | 0.0 | .989 | normal 5 | 33 |
| outliers+pos | p100 | 5/5 | 0.0 | .988 | normal 5 | 347 |
| outliers+pos | p500_n50 | 1/5 | 0.2 | -30.7 | normal 4, **lognormal 1** | 19 |

- The rule fixes the LogNormal cell: v2 goes from 0/5 exact with ~15 spurious roots (p100) and 0-2/5 (p500_n50) under Normal to 10/10 exact, R2 .98, no FP. Cost: p100 takes ~345 s/run because both families are fitted and LogNormal search is slow.
- It does not switch on clean Normal data (10/10 Normal on `none+pos`).
- It does switch wrongly once: `outliers+pos`, p500_n50, one seed chose LogNormal (gross outliers look heavy-tailed multiplicative); that run has test R2 -30.7 because exp() of the log-scale fit extrapolates badly. The other 4 seeds of that cell stay Normal but only 1/5 is exact anyway (the outlier failure is unchanged).
- Coverage for LogNormal-chosen runs is not reported (coefficients are on the log scale).

## Honest failures and caveats

- **Nobody survives p500_n50 + outliers (1/5 at best), + dense small effects (1/5), + a dropped true input (0-1/5), or lognormal data (0-2/5).** With N=50, 2-3 gross outliers or a missing driver put the residual noise far above the SNR=10 the prior was tuned for; all methods lose support and R2 collapses (v2 R2 .18 outliers, .34 omit). v2 is not better than spike-and-slab or the graph-linear sampler there; on omit v2's test R2 (.34) is worse than glin/ss/susie (.55-.58).
- **v2 gets no robustness from the Normal likelihood**: t(3), outliers and heteroscedastic noise are fine at p100 (N=2000) but v2 is no better than glin / ss. Intervals under heteroscedasticity undercover (p500_n50: v2 .72, glin .76 vs .90 nominal; p100 .84-.88). Outlier coverage of 1.00 is on few intervals (5-7) when most runs lose the support.
- **Dense small effects at p100 are a definitional failure, not noise**: with N=2000 each N(0,.05²) coefficient is ~2 se, so every Bayesian method (v2, glin, ss) selects ~50 of the 95 small inputs ("FP" 53-59). SuSiE alone stays at 4.8 FP because it caps at L=10 effects, at the price of R2 .972 vs .988. Whether that is an error depends on the definition of "true support".
- **Correlation .99**: v2 stays exact (10/10, coverage .92); glin loses 2/5 at p500_n50 and its intervals undercover (.68-.71) at p500_n50 even at rho .95; spike-and-slab fails (1/5 p100, 0/5 p500_n50 at .99); SuSiE 3/5 at p500_n50. Lasso never gets an exact support in any setting (always 4-32 FP), also in the clean control.
- **Non-elementary (tanh + |x|)**: nobody is "exact" by construction (the truth has 2 extra non-linear terms). The linear methods add 1 FP (one of x_a, x_b as a linear proxy) and R2 .944; v2 adds sin/cos/cube roots and reaches R2 .982 at p100 but with 8 FP roots on average (it fits noise-level structure: 16 roots in seed 0), and at p500_n50 it is the same as the linear methods (R2 .932, 1 FP). So v2 does pick up the odd terms at N=2000 (sin(x1) ~ tanh) but with a cost in spurious roots; it did not find tanh or |x| exactly.
- **LogNormal data fit as Normal**: v2 at p100 returns 15 spurious roots on average (exp/mul/sin of unrelated inputs) trying to explain the multiplicative structure, 0/5 exact, and takes 328 s per run; ss / susie keep the exact linear support (5/5) but with R2 .57; at p500_n50 all fail. The domain rule (run LogNormal too) was NOT applied here, as the brief asks for fit as Normal; it would be the correct fix.
- **Cost**: v2 33-44 s per run at p100 (up to 92 s nonelem, 328 s lognormal), 10-18 s at p500_n50; glin <1-5 s at p100, 19-43 s at p500_n50; ss 6-40 s; susie / lasso ~0-1 s. Wall times were measured with 4 processes in parallel on a 4-core box.
- Only 5 seeds per cell: differences of one run (20%) are not significant; coverage cells have 25 intervals (se ~.06).
- p500_n50 test R2 is against 2000 test points but selected on 50, so values like .18 for outliers reflect lost supports.
