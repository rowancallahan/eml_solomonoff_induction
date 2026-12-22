# Linear truths: the fit has to be close to the lowest held-out MAE (branch core-linear)

Benchmark `core_linear.py`, tables `core_linear_report.py`, method `linear.py` + `graph_eml.fast`. Results: `results/core_linear_*.jsonl`.

## Benchmark
69 cells (n 50-1000, p 5-5000, 0-40 nonzero coefficients or dense, SNR .5-20 as a variance ratio, independent / AR(1) / near-duplicate inputs, equal or decade-spread coefficients, normal / t3 / unequal-variance noise). Development seeds 700,000-700,684, 5 per cell; fresh seeds 710,000-710,684, 5 per cell.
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

## Fresh seeds (69 cells x 5, code frozen at 93ed91d, rule fixed before the first row was read)
Against v2 at 0de6748 (the faster version), same harness and time budget; memory limit 5 GB per fit for v2, 8 GB for the new code. Full table at the end.

| | new | v2 |
|---|---|---|
| error, geometric mean over 69 cells (1 = best baseline of the cell) | .965 | 1.107 |
| cells within 10% / 25% | 47 / 59 | 36 / 47 |
| worst cell | 1.62 | 3.29 |
| s <= 5, p > n (149 runs): error; exact | .925; 51% | .951; 62% |
| s <= 5, p <= n (35-40 runs): error; exact | 1.074; 80% | .971; 89% |
| s >= 10 (115): error | .959 | 1.232 |
| dense truths (40): error | 1.002 | 1.704 |
| runs without an answer | 1 of 345 | 0 of 345 |

- **The gain is in many terms and dense truths:** error ratio new / v2 .78 [.68, .86] and .55 [.42, .70] (95% bootstrap over cells and runs).
- **With few terms there is no gain over v2.** Error ratio 1.00 [.88, 1.12] (p > n: .97 [.83, 1.14]; p <= n: 1.09 [1.01, 1.20], worse). Exact recovery is lower: 109 against 128 of 189 runs, 8 gained and 27 lost (sign test p = .002). In 21 of the 27 the answer is dense, mostly with P(dense) between .5 and .67; in 6 it has extra terms.
- Within few terms it trades: far better at n = 50, p >= 500 or SNR 2 (.34 to .5 of v2's error), worse at n = 100, p = 500, SNR 5 (1.2 to 1.4; unequal variance 2.56).
- The missing run (710242, unequal variance) is a failure of the new code: a spurious ln root that is not finite at 3 of 2,000 test points. v2 answers it at 1.04 times the best baseline. That seed is left out of both columns.

### Tried after reading the fresh seeds: dense = size p (not adopted)
"A weight on every input" is size k = p, so the switch would cost its prior mass, 1 / (p + 1)^2, instead of 1 bit. Refit of all 140 development runs (`results/core_linear_dense_as_size_p_dev.jsonl`). Criterion set beforehand: s <= 5 exact at least v2's (53 against 54 of 76: failed by one run), error within 3% of v2 (.978), s >= 10 and dense truths at least 10% below v2 (.724).
It removes the dense answers for few terms (16% to 0) and costs dense truths (error .998 to 1.136) and s >= 10 (.953 to 1.017). The runs v2 still wins are sparse with 1-2 extra terms: the size prior charges less per term than v2 did. Development is a weak test here: the 1-bit version is only 2 exact runs behind v2 there, 19 of 189 on the fresh seeds. A scan of 0-8 extra bits on stored development states had been looked at before (50 to 53 exact of 79, v2 54).

## 28 real sets (new code with 200 s; stored rows of the others with 600 s)
| mean / median error, median predictor = 1 | new | v2 | ridge | lasso | susieR | TabPFN | boosting |
|---|---|---|---|---|---|---|---|
| in range | .570 / .579 | .616 / .660 | .704 / .716 | .715 / .719 | .735 / .725 | .470 / .423 | .561 / .581 |
| extrapolation | 8.69 / .597 | 1.21 / .702 | 1.38 / .670 | .79 / .668 | .73 / .676 | .54 / .533 | .64 / .608 |

14 linear and 14 non-linear answers. In range against v2: 7 sets more than 5% better, 1 worse (auto_mpg). The extrapolation mean is ruined by two exp-output equations with non-linear roots: uci_yacht (212.6; v2 2.07) and house_16H (8.1; v2 .74). They come from the non-linear search, not from the linear part. Yacht: -70.3 / (.234 + x2 - x6) and -78.5 ln(x2 - x6) cancel in range and not outside it; both are finite on the training box, so a finiteness condition does not reject them. House_16H: the plain term 27.5 x10 under exp, at up to 15 times the training range. v2 is an earlier version here, so part of the difference is the speed merge.

HARM_HERE

## Limits
- Non-linear graphs still use g = N and have no dense term, so a law plus many small linear effects is not covered. Lognormal and Poisson noise skip the linear object.
- The size prior was chosen among 7 by reweighting development runs. Geometric(1/2) was slightly better with few terms and much worse with many (n = 200, p = 1000, s = 20, AR .9: .57 against .33 for the one used; lasso .35).
- With few terms and p <= n both reports are about 7% above the best baseline and about 9% above v2: the dense switch costs only 1 bit, and an extra term costs less than in v2.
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
7. Two steps (first dense or not by P(dense) > 1/2, then the best state in that class), tried on 134 development runs after the fresh run had been read, and not adopted: no group gets more than 5% worse (s <= 5: .927 against .941), but exact recovery for s <= 5 stays at 52 of 76, and the criterion set beforehand asked for more.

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

Fresh seeds, all 5 per cell (344 runs):

| truths | runs | method | MAE / best baseline (cell means, geometric mean) | cells within 10% | noisy y, within 10% | terms | extra terms | missed terms | exact | empty | dense, terms when sparse |
|---|---|---|---|---|---|---|---|---|---|
| few (s <= 5) | 184 | ONE equation (MAP model) | 0.952 | 21/37 | 36/37 | 249.5 | 246.01 | 0.38 | 57% | 9 | 24%, 3.7 |
| few (s <= 5) | 184 | averaged | 0.950 | 23/37 | 37/37 | 756.0 | 752.07 | 0.00 | 0% | 0 |  |
| few (s <= 5) | 184 | P > 1/2 | 0.976 | 26/37 | 34/37 | 3.3 | 0.17 | 0.74 | 64% | 24 |  |
| few (s <= 5) | 184 | P > 3/4 | 1.082 | 25/37 | 30/37 | 3.1 | 0.05 | 0.91 | 64% | 30 |  |
| few (s <= 5) | 184 | v2 | 0.954 | 28/37 | 33/37 | 3.1 | 0.14 | 0.94 | 67% | 29 |  |
| few (s <= 5) | 184 | susieR | 1.022 | 32/37 | 36/37 | 3.0 | 0.14 | 1.05 | 64% | 30 |  |
| few (s <= 5) | 184 | lasso | 1.688 | 11/37 | 28/37 | 22.7 | 19.18 | 0.37 | 1% | 5 |  |
| few, p > n | 149 | ONE equation (MAP model) | 0.925 | 17/30 | 29/30 | 305.3 | 301.81 | 0.46 | 51% | 9 | 28%, 3.6 |
| few, p > n | 149 | averaged | 0.924 | 18/30 | 30/30 | 899.3 | 895.40 | 0.00 | 0% | 0 |  |
| few, p > n | 149 | P > 1/2 | 0.963 | 21/30 | 27/30 | 3.2 | 0.15 | 0.89 | 60% | 24 |  |
| few, p > n | 149 | P > 3/4 | 1.071 | 20/30 | 24/30 | 2.9 | 0.04 | 1.08 | 59% | 30 |  |
| few, p > n | 149 | v2 | 0.951 | 21/30 | 26/30 | 2.9 | 0.14 | 1.13 | 62% | 29 |  |
| few, p > n | 149 | susieR | 1.027 | 25/30 | 29/30 | 2.8 | 0.14 | 1.26 | 58% | 30 |  |
| few, p > n | 149 | lasso | 1.625 | 11/30 | 22/30 | 24.9 | 21.41 | 0.46 | 1% | 5 |  |
| few, p <= n | 35 | ONE equation (MAP model) | 1.074 | 4/7 | 7/7 | 12.2 | 8.43 | 0.06 | 80% | 0 | 9%, 4.0 |
| few, p <= n | 35 | averaged | 1.070 | 5/7 | 7/7 | 145.7 | 141.86 | 0.00 | 0% | 0 |  |
| few, p <= n | 35 | P > 1/2 | 1.036 | 5/7 | 7/7 | 4.0 | 0.26 | 0.11 | 77% | 0 |  |
| few, p <= n | 35 | P > 3/4 | 1.131 | 5/7 | 6/7 | 3.8 | 0.11 | 0.20 | 83% | 0 |  |
| few, p <= n | 35 | v2 | 0.971 | 7/7 | 7/7 | 3.8 | 0.11 | 0.14 | 89% | 0 |  |
| few, p <= n | 35 | susieR | 1.000 | 7/7 | 7/7 | 3.8 | 0.11 | 0.17 | 89% | 0 |  |
| few, p <= n | 35 | lasso | 1.986 | 0/7 | 6/7 | 13.6 | 9.71 | 0.00 | 0% | 0 |  |
| many (s >= 10) | 115 | ONE equation (MAP model) | 0.959 | 18/23 | 20/23 | 606.1 | 584.14 | 1.94 | 9% | 11 | 76%, 14.4 |
| many (s >= 10) | 115 | averaged | 0.919 | 21/23 | 22/23 | 937.6 | 913.83 | 0.10 | 0% | 0 |  |
| many (s >= 10) | 115 | P > 1/2 | 1.208 | 9/23 | 12/23 | 6.6 | 1.17 | 18.45 | 5% | 69 |  |
| many (s >= 10) | 115 | P > 3/4 | 1.261 | 8/23 | 11/23 | 5.0 | 0.42 | 19.36 | 9% | 73 |  |
| many (s >= 10) | 115 | v2 | 1.232 | 6/23 | 11/23 | 4.7 | 0.80 | 20.03 | 10% | 66 |  |
| many (s >= 10) | 115 | susieR | 1.333 | 5/23 | 11/23 | 1.8 | 0.47 | 22.57 | 0% | 58 |  |
| many (s >= 10) | 115 | lasso | 1.030 | 21/23 | 23/23 | 56.5 | 43.10 | 10.51 | 0% | 6 |  |
| dense | 40 | ONE equation (MAP model) | 1.002 | 8/8 | 8/8 | 55.6 | 0.00 | 0.00 | 100% | 0 | 100% |
| dense | 40 | averaged | 1.015 | 8/8 | 8/8 | 55.6 | 0.00 | 0.00 | 100% | 0 |  |
| dense | 40 | P > 1/2 | 1.308 | 3/8 | 4/8 | 15.6 | 0.00 | 40.00 | 38% | 25 |  |
| dense | 40 | P > 3/4 | 1.308 | 3/8 | 4/8 | 15.6 | 0.00 | 40.00 | 38% | 25 |  |
| dense | 40 | v2 | 1.704 | 1/8 | 2/8 | 0.8 | 0.00 | 54.85 | 12% | 31 |  |
| dense | 40 | susieR | 1.434 | 1/8 | 5/8 | 0.8 | 0.00 | 54.83 | 12% | 29 |  |
| dense | 40 | lasso | 1.147 | 3/8 | 7/8 | 34.0 | 0.00 | 21.57 | 48% | 3 |  |
| null | 5 | ONE equation (MAP model) | 1.359 | 0/1 | 1/1 | 100.0 | 100.00 | 0.00 | 80% | 4 | 20%, 0.0 |
| null | 5 | averaged | 1.334 | 0/1 | 1/1 | 500.0 | 500.00 | 0.00 | 0% | 0 |  |
| null | 5 | P > 1/2 | 0.730 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 5 |  |
| null | 5 | P > 3/4 | 0.730 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 5 |  |
| null | 5 | v2 | 0.730 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 5 |  |
| null | 5 | susieR | 1.000 | 1/1 | 1/1 | 0.0 | 0.00 | 0.00 | 100% | 5 |  |
| null | 5 | lasso | 1.501 | 0/1 | 1/1 | 4.6 | 4.60 | 0.00 | 40% | 2 |  |
| near-copies | 10 | ONE equation (MAP model) | 1.115 | 1/2 | 2/2 | 502.5 | 481.20 | 1.20 | 0% | 0 | 50%, 5.0 |
| near-copies | 10 | averaged | 0.969 | 2/2 | 2/2 | 632.9 | 611.60 | 1.20 | 0% | 0 |  |
| near-copies | 10 | P > 1/2 | 2.841 | 0/2 | 1/2 | 9.5 | 5.50 | 18.50 | 0% | 0 |  |
| near-copies | 10 | P > 3/4 | 4.112 | 0/2 | 0/2 | 2.9 | 1.50 | 21.10 | 0% | 3 |  |
| near-copies | 10 | v2 | 1.271 | 0/2 | 2/2 | 9.4 | 6.30 | 19.40 | 0% | 0 |  |
| near-copies | 10 | susieR | 1.132 | 1/2 | 2/2 | 6.3 | 3.90 | 20.10 | 0% | 0 |  |
| near-copies | 10 | lasso | 1.373 | 1/2 | 1/2 | 55.2 | 47.20 | 14.50 | 0% | 0 |  |
| AR .9 | 95 | ONE equation (MAP model) | 0.969 | 13/19 | 18/19 | 645.3 | 633.88 | 0.76 | 28% | 4 | 61%, 2.9 |
| AR .9 | 95 | averaged | 0.953 | 16/19 | 19/19 | 1015.8 | 1003.58 | 0.00 | 0% | 0 |  |
| AR .9 | 95 | P > 1/2 | 1.249 | 8/19 | 10/19 | 2.9 | 0.62 | 9.92 | 29% | 43 |  |
| AR .9 | 95 | P > 3/4 | 1.546 | 4/19 | 7/19 | 2.1 | 0.25 | 10.40 | 25% | 45 |  |
| AR .9 | 95 | v2 | 1.179 | 8/19 | 12/19 | 2.8 | 0.56 | 9.93 | 32% | 27 |  |
| AR .9 | 95 | susieR | 1.136 | 10/19 | 15/19 | 2.4 | 0.41 | 10.22 | 28% | 26 |  |
| AR .9 | 95 | lasso | 1.222 | 11/19 | 18/19 | 34.6 | 28.28 | 5.86 | 0% | 3 |  |
