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
Pick: **the sparse equation at P > 3/4** as the one equation to show, with the posterior mean kept for prediction. The reason is parsimony, not error. On 134 development runs with few true terms, against P > 1/2, it has .01 extra terms against .14 and 72% exact against 69%, and pays for it with 4% more error (1.022 against .978 of the best baseline) and .12 more missed terms.
The posterior mean is not a sparse equation: it has a (mostly tiny) coefficient on all p inputs, and its "extra terms" column counts only the listed support. With many weak terms or a dense truth no sparse equation predicts as well as it does.

| truths | runs | method | MAE / best baseline (cell means, geometric mean) | cells within 10% | noisy y, within 10% | extra terms | missed terms | exact |
|---|---|---|---|---|---|---|---|---|
| few (s <= 5) | 74 | now | 0.959 | 25/37 | 37/37 | 0.01 | 0.89 | 72% |
| few (s <= 5) | 74 | P > 1/2 | 0.978 | 29/37 | 33/37 | 0.14 | 0.77 | 69% |
| few (s <= 5) | 74 | P > 3/4 | 1.022 | 27/37 | 31/37 | 0.01 | 0.89 | 72% |
| few (s <= 5) | 74 | v2 | 0.957 | 27/37 | 31/37 | 0.14 | 0.99 | 70% |
| few (s <= 5) | 74 | susieR | 1.041 | 32/37 | 34/37 | 0.12 | 1.08 | 65% |
| few (s <= 5) | 74 | lasso | 1.757 | 12/37 | 28/37 | 18.85 | 0.46 | 0% |
| many (s >= 10) | 42 | now | 0.918 | 19/21 | 20/21 | 0.36 | 19.14 | 14% |
| many (s >= 10) | 42 | P > 1/2 | 1.186 | 8/21 | 11/21 | 1.10 | 18.21 | 5% |
| many (s >= 10) | 42 | P > 3/4 | 1.230 | 8/21 | 9/21 | 0.36 | 19.14 | 14% |
| many (s >= 10) | 42 | v2 | 1.338 | 6/21 | 9/21 | 0.62 | 20.29 | 5% |
| many (s >= 10) | 42 | susieR | 1.332 | 6/21 | 11/21 | 0.33 | 21.57 | 0% |
| many (s >= 10) | 42 | lasso | 1.031 | 20/21 | 20/21 | 32.93 | 10.52 | 0% |
| dense | 16 | now | 1.006 | 8/8 | 8/8 | 0.00 | 40.00 | 38% |
| dense | 16 | P > 1/2 | 1.319 | 3/8 | 3/8 | 0.00 | 40.00 | 38% |
| dense | 16 | P > 3/4 | 1.319 | 3/8 | 3/8 | 0.00 | 40.00 | 38% |
| dense | 16 | v2 | 1.693 | 1/8 | 1/8 | 0.00 | 54.56 | 12% |
| dense | 16 | susieR | 1.414 | 1/8 | 4/8 | 0.00 | 54.81 | 12% |
| dense | 16 | lasso | 1.211 | 2/8 | 6/8 | 0.00 | 18.88 | 31% |
| null | 2 | now | 1.015 | 1/1 | 1/1 | 0.00 | 0.00 | 100% |
| null | 2 | P > 1/2 | 1.000 | 1/1 | 1/1 | 0.00 | 0.00 | 100% |
| null | 2 | P > 3/4 | 1.000 | 1/1 | 1/1 | 0.00 | 0.00 | 100% |
| null | 2 | v2 | 1.000 | 1/1 | 1/1 | 0.00 | 0.00 | 100% |
| null | 2 | susieR | 1.013 | 1/1 | 1/1 | 0.00 | 0.00 | 100% |
| null | 2 | lasso | 1.055 | 1/1 | 1/1 | 1.50 | 0.00 | 50% |
