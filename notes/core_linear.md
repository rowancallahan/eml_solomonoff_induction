# Linear truths: the fit has to be close to the lowest held-out MAE (branch core-linear)

Benchmark `core_linear.py`, tables `core_linear_report.py`, method `linear.py` + `graph_eml.fast`. Results: `results/core_linear_*.jsonl`.

## Benchmark
69 cells (n 50-1000, p 5-5000, 0-40 nonzero coefficients or dense, SNR .5-20 as a variance ratio, independent / AR(1) / near-duplicate inputs, equal or decade-spread coefficients, normal / t3 / unequal-variance noise). Development seeds 700,000-700,684, 5 per cell; fresh seeds 710,000-710,682, 3 per cell.
Baselines: OLS (p < n), ridge, lasso, elastic net (all CV), lasso + OLS, susieR 0.12.35 (L = min(50, p)), oracle OLS. "Best baseline" = the lowest cell mean, so the comparison is against a method picked with hindsight for each cell.
Not run: BoomSpikeSlab (CRAN blocked here, the PyPI source build failed), horseshoe (no quick reference package), TabPFN (earlier fits at p >= 100 took about 10 minutes each; no CPU torch here).

## Why v2 failed
- **The prior and g, not the search.** Each linear term cost about 9 nats of code, and g = N expects a signal / noise ratio that grows with k. From about 10 terms the truth scored below the empty model, so v2 answered "constant": every dense cell, most cells with 10 or more terms, and few terms at small n or SNR <= 1.
- **Correlated inputs:** a few proxies instead of the set.
- **Memory:** 1 of 345 runs (unequal variance, seed 700242) went non-linear and died in the deep move's tables, above 8 GB.

## What changed
1. **One linear object** (graph prior): a subset S of the inputs, P(k) = 1 / ((k + 1)(k + 2)), then 1 / C(p, k). This is a geometric prior on the size with its rate integrated out; 1 / C(p, k) is the multiplicity correction of Scott and Berger (2010). Non-linear roots keep their code. The total still sums to <= 1.
2. **Scale of b on a grid** instead of g = N (linear graphs only). This matters for large k: at n = 200, p = 500, s = 40 it moved the truth from 85 to about 23-42 nats below the best model.
3. **Dense term** Z u, u ~ N(0, lam s2 I), integrated out, one switch and one variance, as in BSLMM (Zhou, Carbonetto and Stephens 2013). This is what matches ridge in the dense and weak-signal cells.
4. **Inference: sequential Monte Carlo over k.** Chains did not cross the barrier between "dense" and "k terms", and agreed on the wrong side. Particles grow one input at a time at 10 fixed scales; Z_{k+1} / Z_k is a two-sided (Bennett 1976) estimate; samples are reweighted to the full target. If two runs disagree, 16 informed chains (Zanella 2020) continue from the samples.
5. **Early stop.** The non-linear search starts only if one non-linear root (or the exp top) beats the MAP linear graph by 3 nats in the same evidence.

The answer is one linear equation, the posterior mean, plus a support: inputs with inclusion probability > 3/4. No baseline is called anywhere.

## Checks
- Collapsed score = brute-force multivariate t density (1e-7); every add / delete / swap score = direct score; `gain` = brute-force evidence ratio.
- SMC against enumeration of all 2^9 subsets: log Z within .1, inclusion within .05.
- Graph model: 236 random fast neighbour scores = exact scores after the prior change.

RESULTS_HERE

## Limits
- Non-linear graphs still use g = N and have no dense term, so a law plus many small linear effects is not covered. Lognormal and Poisson noise skip the linear object.
- The size prior was chosen among 7 by reweighting development runs. Geometric(1/2) was slightly better with few terms and much worse with many (n = 200, p = 1000, s = 20, AR .9: .57 against .33 for the one used; lasso .35).
- With few strong terms the averaged equation is 10-25% above the best baseline on the noiseless mean, because it keeps a little weight on extra inputs; against noisy y this is about 1%.
- n = 200, p = 500, s = 40: still behind lasso; the sampler has not fully equilibrated there.
- The deep move's table cache is unchanged, so a non-linear truth at p >= 500 can still run out of memory.

## Reporting rule, chosen on development seeds before any row of the frozen fresh-seed run was opened
**The one equation: inputs with P > 3/4.** The posterior mean is a second column, "averaged": it has a (mostly tiny) coefficient on all p inputs, so it predicts well but is not a short equation.
- Against P > 1/2 the reason is parsimony, not error: for s <= 5, .01 extra terms against .14, for 4% more error and .12 more missed terms.
- Decoupled (`linear.decouple`, after Hahn and Carvalho 2015: smallest projection of the averaged fit within the posterior variance of the fit) was tried and dropped. The criterion, fixed beforehand, was: better than P > 3/4 for s >= 10 and for dense truths, not worse for s <= 5. It is better for s >= 10 (1.148 against 1.216) but worse on dense truths (1.564 against 1.319). For s <= 5 it has the lowest error of all rules (.924), with more extra terms (.30) and fewer exact supports (64% against 71%).

130 of the 134 development runs (the other 4, all slow cells with s >= 10, were still running; every dense run is included). Error = MAE / best baseline of the cell, geometric mean over cells.

| truths | runs | method | MAE / best baseline (cell means, geometric mean) | cells within 10% | noisy y, within 10% | terms | extra terms | missed terms | exact |
|---|---|---|---|---|---|---|---|---|---|
| few (s <= 5) | 73 | averaged | 0.966 | 25/37 | 37/37 | 696.4 | 692.51 | 0.00 | 0% |
| few (s <= 5) | 73 | decoupled | 0.924 | 29/37 | 37/37 | 3.4 | 0.30 | 0.79 | 64% |
| few (s <= 5) | 73 | P > 1/2 | 0.991 | 28/37 | 32/37 | 3.3 | 0.14 | 0.78 | 68% |
| few (s <= 5) | 73 | P > 3/4 | 1.035 | 26/37 | 30/37 | 3.0 | 0.01 | 0.90 | 71% |
| few (s <= 5) | 73 | v2 | 0.969 | 27/37 | 31/37 | 3.1 | 0.14 | 1.00 | 70% |
| few (s <= 5) | 73 | susieR | 1.034 | 33/37 | 35/37 | 3.0 | 0.12 | 1.05 | 66% |
| few (s <= 5) | 73 | lasso | 1.760 | 12/37 | 28/37 | 22.0 | 18.51 | 0.47 | 0% |
| many (s >= 10) | 39 | averaged | 0.917 | 19/21 | 20/21 | 528.2 | 506.15 | 0.00 | 0% |
| many (s >= 10) | 39 | decoupled | 1.148 | 7/21 | 12/21 | 7.6 | 2.87 | 17.28 | 0% |
| many (s >= 10) | 39 | P > 1/2 | 1.164 | 9/21 | 11/21 | 4.4 | 0.82 | 18.49 | 5% |
| many (s >= 10) | 39 | P > 3/4 | 1.216 | 8/21 | 9/21 | 3.2 | 0.33 | 19.21 | 13% |
| many (s >= 10) | 39 | v2 | 1.346 | 6/21 | 9/21 | 2.4 | 0.36 | 20.03 | 5% |
| many (s >= 10) | 39 | susieR | 1.342 | 6/21 | 11/21 | 0.8 | 0.18 | 21.38 | 0% |
| many (s >= 10) | 39 | lasso | 1.031 | 20/21 | 20/21 | 41.6 | 30.21 | 10.62 | 0% |
| dense | 16 | averaged | 1.006 | 8/8 | 8/8 | 55.6 | 0.00 | 0.00 | 100% |
| dense | 16 | decoupled | 1.564 | 1/8 | 2/8 | 16.6 | 0.00 | 39.00 | 12% |
| dense | 16 | P > 1/2 | 1.319 | 3/8 | 3/8 | 15.6 | 0.00 | 40.00 | 38% |
| dense | 16 | P > 3/4 | 1.319 | 3/8 | 3/8 | 15.6 | 0.00 | 40.00 | 38% |
| dense | 16 | v2 | 1.693 | 1/8 | 1/8 | 1.1 | 0.00 | 54.56 | 12% |
| dense | 16 | susieR | 1.414 | 1/8 | 4/8 | 0.8 | 0.00 | 54.81 | 12% |
| dense | 16 | lasso | 1.211 | 2/8 | 6/8 | 36.8 | 0.00 | 18.88 | 31% |
| null | 2 | averaged | 1.015 | 1/1 | 1/1 | 500.0 | 500.00 | 0.00 | 0% |
| null | 2 | decoupled | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% |
| null | 2 | P > 1/2 | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% |
| null | 2 | P > 3/4 | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% |
| null | 2 | v2 | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% |
| null | 2 | susieR | 1.013 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% |
| null | 2 | lasso | 1.055 | 1/1 | 1/1 | 1.5 | 1.50 | 0.00 | 50% |
