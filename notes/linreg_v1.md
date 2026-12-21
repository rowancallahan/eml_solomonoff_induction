| p | method | recovered (exact support & 3 sd) | exact support | TP | FP | missed | max coef err | wall s | iters to conv |
|---|---|---|---|---|---|---|---|---|---|
| 100 | bb | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 0.015 | 0.1 | 6 |
| 100 | bbp | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 0.015 | 0.1 | 6 |
| 100 | poisson | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 0.015 | 0.1 | 6 |
| 100 | lasso | 0/5 | 0/5 | 5.0/5 | 16.4 | 0.0 | 0.027 | 0.0 | - |
| 100 | oracle | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 0.014 | 0.0 | - |
| 500 | bb | 5/5 | 5/5 | 25.0/25 | 0.0 | 0.0 | 0.039 | 1.3 | 58 |
| 500 | bbp | 5/5 | 5/5 | 25.0/25 | 0.0 | 0.0 | 0.039 | 1.3 | 55 |
| 500 | poisson | 5/5 | 5/5 | 25.0/25 | 0.0 | 0.0 | 0.039 | 1.3 | 55 |
| 500 | lasso | 0/5 | 0/5 | 25.0/25 | 52.0 | 0.0 | 0.062 | 0.1 | - |
| 500 | oracle | 5/5 | 5/5 | 25.0/25 | 0.0 | 0.0 | 0.038 | 0.0 | - |
| 1000 | bb | 3/5 | 3/5 | 50.0/50 | 0.4 | 0.0 | 0.061 | 7.9 | 171 |
| 1000 | bbp | 5/5 | 5/5 | 50.0/50 | 0.0 | 0.0 | 0.062 | 7.7 | 133 |
| 1000 | poisson | 5/5 | 5/5 | 50.0/50 | 0.0 | 0.0 | 0.062 | 7.7 | 132 |
| 1000 | lasso | 0/5 | 0/5 | 50.0/50 | 121.4 | 0.0 | 0.094 | 0.4 | - |
| 1000 | oracle | 5/5 | 5/5 | 50.0/50 | 0.0 | 0.0 | 0.062 | 0.0 | - |

"iters to conv" = first iteration at which the log posterior is within 2 nats of its second-half median. Each iteration is one informed add, delete or swap.
Lasso: LassoCV(cv=5) support = nonzero coefficients. Oracle: OLS on the true support, with the same 3 sd criterion.

![linreg](../figures/linreg_v1.png)

## Verdict
- p = 100 and p = 500: the MCMC recovered all 5 of 5 seeds, with the support and coefficients identical to the oracle OLS (max coefficient error equal to the oracle's).
- p = 1000 (k = 50): 5 of 5 with BB(1,p) or Poisson(1); 3 of 5 with BB(1,1), where the failures are single false positives. No misses anywhere. Mean wall time about 8 s per run. The chain reaches stationarity in about 130–170 informed moves, roughly 3 moves per true term. p = 1000 does not break the sampler.
- LassoCV never recovered the support (16 / 52 / 121 false positives on average, with no misses). It is faster (≤ 0.4 s), but it does not select a model.
- The oracle itself would fail the 3-sd test by chance in some runs at k = 50; here it passed 5 of 5, so no seed was lost to that.
- Caveats: only 5 seeds per setting. Independent standard-normal columns and SNR 10 make this the easy regime (every true |t| ≥ 24). Correlated designs or low SNR were not tested. The informed MH moves were never run inside the full `Graph` MCMC loop (the layered DAG moves); this is the K-roots-on-leaves special case with its own sampler.

## Needed change in graph_eml.py (not made; branch rule)
1. Allow K up to p (or at least 100): the root count cap `kmax` and the `K ~ Poisson(1)` root prior should become a beta-binomial over the input leaves, `lpS` in `linreg_mcmc_v1.py`.
2. Replace radd/rdel with the informed add / delete / swap above for roots whose source is a leaf. The roots-as-set bookkeeping (`pair`, `ll1` with QR) is O(N·K) per candidate and does not scale to K = 50.
