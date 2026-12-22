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
5. **Early stop.** The non-linear search starts only if one non-linear root, or the exp output, beats the MAP linear graph by 3 nats in the same evidence, summed over the slab scale. A first version used the single MAP scale; with S empty that scale is arbitrary (.01), and three real sets (grid_stability, house_16H, california_housing) were wrongly called linear. The check tests one root at a time, so a law that needs two at once can still be missed.

No baseline is called anywhere.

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

## Reporting rule
**The ONE equation = the MAP state of the whole model** (`linear.best`): the most probable (S, dense term on / off), summed over the scales, with the posterior mean coefficients given that state. Dense off: a sparse equation with |S| terms. Dense on: "dense linear", S plus small weights on all inputs. Side column "averaged": the posterior mean over all states.

The rule changed five times, always on development seeds; no row of the frozen fresh run was opened before the last change was committed.
1. P > 1/2, the first version: borderline extra terms in easy cells.
2. P > 3/4: .01 extra terms per run instead of .14 for s <= 5, for 4% more error.
3. Decoupling (`linear.decouple`, after Hahn and Carvalho 2015), tried and dropped: worse than P > 3/4 on dense truths (1.564 against 1.319), which failed the criterion set beforehand. Lowest error of all rules for s <= 5.
4. Back to P > 1/2 (error first) was asked for, but never adopted: every cut on inclusion probabilities fails with near-copies, which share the probability, so that no copy passes (error 2.6 times the best baseline).
5. MAP subset alone: repairs near-copies, but is empty whenever only the dense term explains y (s >= 10: 1.255; AR .9: 1.313).
6. MAP of the whole model: adopted. Criterion set beforehand: within 5% of P > 1/2 in every group. It is better in all of them.

The price: with 10 or more true terms it is usually a dense equation (83% of runs), and in 14% of the runs with s <= 5. "Extra terms" count all p inputs then.

Development runs, seeds 0-1 of each cell without n1000 p5000. Error = MAE / best baseline of the cell, geometric mean over cells. "MAP model" is the adopted rule.

| truths | runs | method | MAE / best baseline (cell means, geometric mean) | cells within 10% | noisy y, within 10% | terms | extra terms | missed terms | exact | empty | dense, terms when sparse |
|---|---|---|---|---|---|---|---|---|---|
| few (s <= 5) | 74 | averaged | 0.959 | 25/37 | 37/37 | 754.6 | 750.68 | 0.00 | 0% | 0 |  |
| few (s <= 5) | 74 | MAP model | 0.939 | 26/37 | 36/37 | 62.4 | 59.01 | 0.51 | 68% | 6 | 14%, 3.4 |
| few (s <= 5) | 74 | MAP S | 0.956 | 27/37 | 33/37 | 3.3 | 0.18 | 0.82 | 70% | 11 |  |
| few (s <= 5) | 74 | decoupled | 0.915 | 29/37 | 37/37 | 3.4 | 0.30 | 0.78 | 65% | 6 |  |
| few (s <= 5) | 74 | P > 1/2 | 0.978 | 29/37 | 33/37 | 3.3 | 0.14 | 0.77 | 69% | 9 |  |
| few (s <= 5) | 74 | P > 3/4 | 1.022 | 27/37 | 31/37 | 3.0 | 0.01 | 0.89 | 72% | 12 |  |
| few (s <= 5) | 74 | v2 | 0.957 | 27/37 | 31/37 | 3.1 | 0.14 | 0.99 | 70% | 11 |  |
| few (s <= 5) | 74 | susieR | 1.041 | 32/37 | 34/37 | 3.0 | 0.12 | 1.08 | 65% | 10 |  |
| few (s <= 5) | 74 | lasso | 1.757 | 12/37 | 28/37 | 22.3 | 18.85 | 0.46 | 0% | 3 |  |
| many (s >= 10) | 42 | averaged | 0.918 | 19/21 | 20/21 | 561.9 | 539.52 | 0.00 | 0% | 0 |  |
| many (s >= 10) | 42 | MAP model | 0.953 | 16/21 | 19/21 | 473.1 | 452.14 | 1.43 | 10% | 3 | 83%, 10.0 |
| many (s >= 10) | 42 | MAP S | 1.255 | 8/21 | 9/21 | 2.7 | 0.24 | 19.88 | 12% | 33 |  |
| many (s >= 10) | 42 | decoupled | 1.143 | 7/21 | 12/21 | 8.4 | 3.17 | 17.12 | 0% | 10 |  |
| many (s >= 10) | 42 | P > 1/2 | 1.186 | 8/21 | 11/21 | 5.3 | 1.10 | 18.21 | 5% | 28 |  |
| many (s >= 10) | 42 | P > 3/4 | 1.230 | 8/21 | 9/21 | 3.6 | 0.36 | 19.14 | 14% | 28 |  |
| many (s >= 10) | 42 | v2 | 1.338 | 6/21 | 9/21 | 2.7 | 0.62 | 20.29 | 5% | 28 |  |
| many (s >= 10) | 42 | susieR | 1.332 | 6/21 | 11/21 | 1.1 | 0.33 | 21.57 | 0% | 24 |  |
| many (s >= 10) | 42 | lasso | 1.031 | 20/21 | 20/21 | 44.8 | 32.93 | 10.52 | 0% | 3 |  |
| dense | 16 | averaged | 1.006 | 8/8 | 8/8 | 55.6 | 0.00 | 0.00 | 100% | 0 |  |
| dense | 16 | MAP model | 0.999 | 8/8 | 8/8 | 55.6 | 0.00 | 0.00 | 100% | 0 | 100% |
| dense | 16 | MAP S | 1.319 | 3/8 | 3/8 | 15.6 | 0.00 | 40.00 | 38% | 10 |  |
| dense | 16 | decoupled | 1.564 | 1/8 | 2/8 | 16.6 | 0.00 | 39.00 | 12% | 1 |  |
| dense | 16 | P > 1/2 | 1.319 | 3/8 | 3/8 | 15.6 | 0.00 | 40.00 | 38% | 10 |  |
| dense | 16 | P > 3/4 | 1.319 | 3/8 | 3/8 | 15.6 | 0.00 | 40.00 | 38% | 10 |  |
| dense | 16 | v2 | 1.693 | 1/8 | 1/8 | 1.1 | 0.00 | 54.56 | 12% | 12 |  |
| dense | 16 | susieR | 1.414 | 1/8 | 4/8 | 0.8 | 0.00 | 54.81 | 12% | 11 |  |
| dense | 16 | lasso | 1.211 | 2/8 | 6/8 | 36.8 | 0.00 | 18.88 | 31% | 0 |  |
| null | 2 | averaged | 1.015 | 1/1 | 1/1 | 500.0 | 500.00 | 0.00 | 0% | 0 |  |
| null | 2 | MAP model | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 2 | 0%, 0.0 |
| null | 2 | MAP S | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 2 |  |
| null | 2 | decoupled | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 2 |  |
| null | 2 | P > 1/2 | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 2 |  |
| null | 2 | P > 3/4 | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 2 |  |
| null | 2 | v2 | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 2 |  |
| null | 2 | susieR | 1.013 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 2 |  |
| null | 2 | lasso | 1.055 | 1/1 | 1/1 | 1.5 | 1.50 | 0.00 | 50% | 1 |  |
| near-copies | 4 | averaged | 1.012 | 1/2 | 2/2 | 750.0 | 727.50 | 0.00 | 0% | 0 |  |
| near-copies | 4 | MAP model | 1.202 | 0/2 | 2/2 | 750.0 | 727.50 | 0.00 | 0% | 0 | 100% |
| near-copies | 4 | MAP S | 1.453 | 1/2 | 1/2 | 5.5 | 3.75 | 20.75 | 0% | 0 |  |
| near-copies | 4 | decoupled | 1.053 | 2/2 | 2/2 | 13.5 | 9.75 | 18.75 | 0% | 0 |  |
| near-copies | 4 | P > 1/2 | 2.566 | 0/2 | 1/2 | 12.0 | 8.25 | 18.75 | 0% | 0 |  |
| near-copies | 4 | P > 3/4 | 3.677 | 0/2 | 0/2 | 5.5 | 4.00 | 21.00 | 0% | 1 |  |
| near-copies | 4 | v2 | 1.102 | 1/2 | 2/2 | 11.2 | 6.75 | 18.00 | 0% | 0 |  |
| near-copies | 4 | susieR | 1.114 | 1/2 | 2/2 | 6.8 | 4.25 | 20.00 | 0% | 0 |  |
| near-copies | 4 | lasso | 1.321 | 1/2 | 1/2 | 67.5 | 59.00 | 14.00 | 0% | 0 |  |
| AR .9 | 36 | averaged | 0.937 | 15/18 | 18/18 | 794.4 | 783.78 | 0.00 | 0% | 0 |  |
| AR .9 | 36 | MAP model | 0.971 | 14/18 | 17/18 | 281.8 | 271.83 | 0.69 | 36% | 2 | 56%, 2.8 |
| AR .9 | 36 | MAP S | 1.313 | 7/18 | 8/18 | 1.4 | 0.06 | 9.36 | 36% | 20 |  |
| AR .9 | 36 | decoupled | 1.027 | 7/18 | 13/18 | 4.3 | 1.72 | 8.08 | 31% | 4 |  |
| AR .9 | 36 | P > 1/2 | 1.202 | 8/18 | 9/18 | 2.3 | 0.22 | 8.61 | 36% | 17 |  |
| AR .9 | 36 | P > 3/4 | 1.423 | 6/18 | 7/18 | 1.6 | 0.00 | 9.11 | 33% | 18 |  |
| AR .9 | 36 | v2 | 1.164 | 7/18 | 9/18 | 2.2 | 0.25 | 8.72 | 36% | 11 |  |
| AR .9 | 36 | susieR | 1.154 | 10/18 | 14/18 | 1.8 | 0.17 | 9.08 | 31% | 11 |  |
| AR .9 | 36 | lasso | 1.233 | 12/18 | 17/18 | 28.3 | 22.58 | 4.94 | 0% | 1 |  |

Near-copies, all 5 development seeds:

| truths | runs | method | MAE / best baseline (cell means, geometric mean) | cells within 10% | noisy y, within 10% | terms | extra terms | missed terms | exact | empty | dense, terms when sparse |
|---|---|---|---|---|---|---|---|---|---|
| near-copies | 10 | averaged | 0.996 | 1/2 | 2/2 | 750.0 | 727.50 | 0.00 | 0% | 0 |  |
| near-copies | 10 | MAP model | 1.131 | 1/2 | 2/2 | 650.9 | 629.10 | 0.70 | 0% | 0 | 80%, 4.5 |
| near-copies | 10 | MAP S | 1.335 | 1/2 | 1/2 | 6.9 | 4.00 | 19.60 | 0% | 0 |  |
| near-copies | 10 | decoupled | 1.099 | 1/2 | 2/2 | 11.7 | 8.90 | 19.70 | 0% | 0 |  |
| near-copies | 10 | P > 1/2 | 2.616 | 0/2 | 1/2 | 10.6 | 7.30 | 19.20 | 0% | 0 |  |
| near-copies | 10 | P > 3/4 | 3.721 | 0/2 | 0/2 | 4.7 | 3.30 | 21.10 | 0% | 4 |  |
| near-copies | 10 | v2 | 1.183 | 1/2 | 2/2 | 9.2 | 5.30 | 18.60 | 0% | 0 |  |
| near-copies | 10 | susieR | 1.131 | 1/2 | 2/2 | 6.2 | 3.30 | 19.60 | 0% | 0 |  |
| near-copies | 10 | lasso | 1.293 | 1/2 | 2/2 | 64.3 | 55.40 | 13.60 | 0% | 0 |  |
