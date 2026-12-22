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

## Fresh block 2: a decision test between three fixed candidates (seeds 711,000-711,682, 69 cells x 3)
v2 (0de6748), 1 bit (93ed91d, the code on this branch) and q = dense as size p (ee94280), all frozen before the first run; nothing read before all 207 runs were in. q was proposed after block 1 had been read and had missed its development criterion by one run; block 2 was opened for it by a later decision. `python core_linear_block2.py DIR` makes the table.

| mark, against v2 | 1 bit | q |
|---|---|---|
| exact, s <= 5 (114 runs, v2 81), not lower by a sign test at .05 | 75 (5 gained, 11 lost, p .21) pass | 80 (5 gained, 6 lost, p 1.0) pass |
| error ratio, s <= 5, at most 1.03 | 1.021 [.92, 1.12] pass | .998 [.91, 1.08] pass |
| error ratio, s >= 10 + dense, at most .90 | .686 [.60, .79] pass | .761 [.66, .86] pass |
| all cells: error; within 10% / 25%; worst | .944; 55 / 65; 1.36 | .975; 49 / 62; 1.72 (v2 1.099; 38 / 47; 2.99) |

Both pass. The first mark has little power at 114 runs: over blocks 1 and 2 the 1-bit version gained 13 and lost 38 exact answers against v2 (p .0006). q against 1 bit: s <= 5 error .978 [.94, 1.00], exact 5 gained and 0 lost; s >= 10 1.117 [1.03, 1.23]; dense 1.086 [1.00, 1.19]; empty in 41 of 90 runs with s >= 10 instead of 10. So q is better for few terms, 1 bit for many. Open, the owner's decision.

### Block 2 in squared error (repeat of the same runs; absolute errors identical)
Squared error was the owner's first criterion, but the marks above were fixed and read on absolute error. Read afterwards on squared error, 1 bit misses the 3% mark for few terms and q passes:

| squared error | 1 bit | q | v2 |
|---|---|---|---|
| ratio to v2, s <= 5 (limit 1.03) | 1.060 [.86, 1.25] | 1.017 [.84, 1.17] | 1 |
| ratio to v2, s >= 10 + dense (limit .90) | .465 [.34, .63] | .584 [.43, .74] | 1 |
| all cells, against the best baseline | .916 | .988 | 1.237 |
| cells within 5% / 10% of the best baseline, of 69 | 41 / 43 | 35 / 37 | 31 / 34 |
| the same for the averaged equation | 43 / 54 | 40 / 45 | |

Inclusion probabilities, stated against true share (block 2): good for s <= 5 (.5-.7: .60 / .60 for 1 bit, .58 / .67 for q; above .99: 1.00 / 1.00), too confident for s >= 10 (.7-.9: .79 / .61 and .80 / .61).

## Variant: sparse subsets with g = N, a scale grid only for the all-inputs part (development, not on this branch)
Patch on ee94280: `results/core_linear_gn.patch`. A sparse linear equation then has the same score as the same graph (checked to 1e-6), so the scale mismatch between linear and non-linear answers is gone for sparse equations. 132 development sets, seeds 0-1:

| group (sets) | arm | MSE / v2 [95%] | MAE / v2 | exact | gained / lost against v2 | extra terms, sparse answers | missed | dense | empty |
|---|---|---|---|---|---|---|---|---|---|
| few terms (s <= 5) (76) | v2 | 1.000 [1.00, 1.00] | 1.000 | 54 | 0 / 0 | 0.13 | 0.96 | 0% | 11 |
| few terms (s <= 5) (76) | q | 0.959 [0.74, 1.20] | 0.978 | 53 | 3 / 4 | 0.22 | 0.74 | 0% | 7 |
| few terms (s <= 5) (76) | gn | 0.907 [0.71, 1.08] | 0.955 | 54 | 3 / 3 | 0.20 | 0.74 | 0% | 7 |
| few, p <= N (16) | v2 | 1.000 [1.00, 1.00] | 1.000 | 16 | 0 / 0 | 0.00 | 0.00 | 0% | 0 |
| few, p <= N (16) | q | 1.132 [0.96, 1.51] | 1.063 | 14 | 0 / 2 | 0.12 | 0.00 | 0% | 0 |
| few, p <= N (16) | gn | 1.131 [0.95, 1.54] | 1.063 | 14 | 0 / 2 | 0.12 | 0.00 | 0% | 0 |
| few, p > N (60) | v2 | 1.000 [1.00, 1.00] | 1.000 | 38 | 0 / 0 | 0.17 | 1.22 | 0% | 11 |
| few, p > N (60) | q | 0.918 [0.67, 1.21] | 0.956 | 39 | 3 / 2 | 0.25 | 0.93 | 0% | 7 |
| few, p > N (60) | gn | 0.855 [0.63, 1.05] | 0.928 | 40 | 3 / 1 | 0.22 | 0.93 | 0% | 7 |
| 10+ terms, p <= N (10) | v2 | 1.000 [1.00, 1.00] | 1.000 | 2 | 0 / 0 | 2.40 | 16.90 | 0% | 1 |
| 10+ terms, p <= N (10) | q | 0.614 [0.43, 0.86] | 0.778 | 2 | 0 / 0 | 3.00 | 11.60 | 50% | 0 |
| 10+ terms, p <= N (10) | gn | 0.601 [0.37, 0.92] | 0.774 | 2 | 0 / 0 | 0.33 | 6.00 | 70% | 0 |
| 10+ terms, p > N (32) | v2 | 1.000 [1.00, 1.00] | 1.000 | 0 | 0 / 0 | 0.06 | 21.34 | 0% | 27 |
| 10+ terms, p > N (32) | q | 0.568 [0.32, 0.89] | 0.754 | 3 | 3 / 0 | 0.52 | 19.10 | 9% | 22 |
| 10+ terms, p > N (32) | gn | 0.543 [0.28, 0.90] | 0.740 | 3 | 3 / 0 | 0.32 | 19.36 | 12% | 21 |
| dense, p <= N (12) | v2 | 1.000 [1.00, 1.00] | 1.000 | 0 | 0 / 0 | 0.00 | 56.08 | 0% | 10 |
| dense, p <= N (12) | q | 0.338 [0.16, 0.68] | 0.579 | 8 | 8 / 0 | 0.00 | 33.75 | 33% | 4 |
| dense, p <= N (12) | gn | 0.341 [0.15, 0.71] | 0.582 | 8 | 8 / 0 | 0.00 | 67.50 | 67% | 4 |
| dense, p > N (2) | v2 | 1.000 [1.00, 1.00] | 1.000 | 0 | 0 / 0 | 0.00 | 100.00 | 0% | 2 |
| dense, p > N (2) | q | 1.000 [1.00, 1.00] | 1.000 | 0 | 0 / 0 | 0.00 | 100.00 | 0% | 2 |
| dense, p > N (2) | gn | 1.000 [1.00, 1.00] | 1.000 | 0 | 0 / 0 | 0.00 | 100.00 | 0% | 2 |
| 10+ terms and dense (56) | v2 | 1.000 [1.00, 1.00] | 1.000 | 2 | 0 / 0 | 0.46 | 30.80 | 0% | 40 |
| 10+ terms and dense (56) | q | 0.526 [0.35, 0.72] | 0.724 | 13 | 11 / 0 | 0.68 | 24.59 | 21% | 28 |
| 10+ terms and dense (56) | gn | 0.512 [0.33, 0.71] | 0.716 | 13 | 11 / 0 | 0.27 | 27.84 | 34% | 27 |
| SNR >= 10 (2) | v2 | 1.000 [1.00, 1.00] | 1.000 | 2 | 0 / 0 | 0.00 | 0.00 | 0% | 0 |
| SNR >= 10 (2) | q | 1.030 [0.97, 1.08] | 1.014 | 2 | 0 / 0 | 0.00 | 0.00 | 0% | 0 |
| SNR >= 10 (2) | gn | 1.159 [0.92, 1.37] | 1.068 | 2 | 0 / 0 | 0.00 | 0.00 | 0% | 0 |
| all (132) | v2 | 1.000 [1.00, 1.00] | 1.000 | 56 | 0 / 0 | 0.27 | 13.62 | 0% | 51 |
| all (132) | q | 0.743 [0.58, 0.90] | 0.861 | 66 | 14 / 4 | 0.39 | 9.48 | 9% | 35 |
| all (132) | gn | 0.711 [0.57, 0.86] | 0.845 | 67 | 14 / 3 | 0.22 | 9.61 | 14% | 34 |

Against q: squared error .957 [.88, 1.01], exact +1 / -0. With one all-inputs state instead of a dense switch on every subset (the smaller form), 130 of 132 answers are the same; the other two are near-copies (n1000 p1000 s40), one 2% and one 33% worse.

### Which part gives the gain: subset prior or all-inputs state (same 132 development sets)
The variant above keeps the new subset prior 1 / ((k + 1)(k + 2) C(p, k)). The small form 917d6b4 (branch synthesis) keeps v2's price per term and only adds the all-inputs state; f258d6a is the same search without that state. "New prior, no all-inputs" is read from the saved states of the variant, not a run of its own.

| group (sets) | arm | MSE / v2 [95%] | exact | gained / lost against v2 | extra, sparse answers | empty | dense |
|---|---|---|---|---|---|---|---|
| few, p <= N (16) | v2 (0de6748) | 1.000 [1.00, 1.00] | 16 | 0 / 0 | 0.00 | 0 | 0% |
| few, p <= N (16) | old prior, no all-inputs (f258d6a) | 1.000 [1.00, 1.00] | 16 | 0 / 0 | 0.00 | 0 | 0% |
| few, p <= N (16) | old prior + all-inputs (917d6b4) | 1.119 [0.97, 1.44] | 15 | 0 / 1 | 0.00 | 0 | 19% |
| few, p <= N (16) | new prior, no all-inputs | 1.131 [0.96, 1.53] | 14 | 0 / 2 | 0.12 | 0 | 0% |
| few, p <= N (16) | new prior + all-inputs (my variant) | 1.131 [0.95, 1.48] | 14 | 0 / 2 | 0.12 | 0 | 0% |
| few, p <= N (16) | q (ee94280) | 1.132 [0.96, 1.57] | 14 | 0 / 2 | 0.12 | 0 | 0% |
| few, p > N (60) | v2 (0de6748) | 1.000 [1.00, 1.00] | 38 | 0 / 0 | 0.17 | 11 | 0% |
| few, p > N (60) | old prior, no all-inputs (f258d6a) | 1.015 [1.00, 1.07] | 38 | 0 / 0 | 0.17 | 11 | 0% |
| few, p > N (60) | old prior + all-inputs (917d6b4) | 1.015 [1.00, 1.07] | 38 | 0 / 0 | 0.17 | 11 | 0% |
| few, p > N (60) | new prior, no all-inputs | 0.855 [0.64, 1.06] | 40 | 3 / 1 | 0.22 | 7 | 0% |
| few, p > N (60) | new prior + all-inputs (my variant) | 0.855 [0.63, 1.06] | 40 | 3 / 1 | 0.22 | 7 | 0% |
| few, p > N (60) | q (ee94280) | 0.918 [0.68, 1.18] | 39 | 3 / 2 | 0.25 | 7 | 0% |
| few, all (76) | v2 (0de6748) | 1.000 [1.00, 1.00] | 54 | 0 / 0 | 0.13 | 11 | 0% |
| few, all (76) | old prior, no all-inputs (f258d6a) | 1.012 [1.00, 1.07] | 54 | 0 / 0 | 0.13 | 11 | 0% |
| few, all (76) | old prior + all-inputs (917d6b4) | 1.036 [1.00, 1.11] | 53 | 0 / 1 | 0.14 | 11 | 4% |
| few, all (76) | new prior, no all-inputs | 0.907 [0.72, 1.09] | 54 | 3 / 3 | 0.20 | 7 | 0% |
| few, all (76) | new prior + all-inputs (my variant) | 0.907 [0.72, 1.09] | 54 | 3 / 3 | 0.20 | 7 | 0% |
| few, all (76) | q (ee94280) | 0.959 [0.74, 1.18] | 53 | 3 / 4 | 0.22 | 7 | 0% |
| 10+, p <= N (10) | v2 (0de6748) | 1.000 [1.00, 1.00] | 2 | 0 / 0 | 2.40 | 1 | 0% |
| 10+, p <= N (10) | old prior, no all-inputs (f258d6a) | 1.001 [1.00, 1.00] | 2 | 0 / 0 | 2.50 | 1 | 0% |
| 10+, p <= N (10) | old prior + all-inputs (917d6b4) | 0.840 [0.39, 2.24] | 0 | 0 / 2 | 0.00 | 0 | 100% |
| 10+, p <= N (10) | new prior, no all-inputs | 0.903 [0.77, 1.00] | 2 | 0 / 0 | 3.40 | 0 | 0% |
| 10+, p <= N (10) | new prior + all-inputs (my variant) | 0.601 [0.39, 0.92] | 2 | 0 / 0 | 0.33 | 0 | 70% |
| 10+, p <= N (10) | q (ee94280) | 0.614 [0.41, 0.87] | 2 | 0 / 0 | 3.00 | 0 | 50% |
| 10+, p > N (32) | v2 (0de6748) | 1.000 [1.00, 1.00] | 0 | 0 / 0 | 0.06 | 27 | 0% |
| 10+, p > N (32) | old prior, no all-inputs (f258d6a) | 1.004 [1.00, 1.02] | 0 | 0 / 0 | 0.06 | 27 | 0% |
| 10+, p > N (32) | old prior + all-inputs (917d6b4) | 0.850 [0.71, 0.99] | 0 | 0 / 0 | 0.00 | 24 | 22% |
| 10+, p > N (32) | new prior, no all-inputs | 0.567 [0.30, 0.94] | 3 | 3 / 0 | 0.56 | 22 | 0% |
| 10+, p > N (32) | new prior + all-inputs (my variant) | 0.543 [0.29, 0.87] | 3 | 3 / 0 | 0.32 | 21 | 12% |
| 10+, p > N (32) | q (ee94280) | 0.568 [0.32, 0.89] | 3 | 3 / 0 | 0.52 | 22 | 9% |
| dense truth (14) | v2 (0de6748) | 1.000 [1.00, 1.00] | 0 | 0 / 0 | 0.00 | 12 | 0% |
| dense truth (14) | old prior, no all-inputs (f258d6a) | 1.000 [1.00, 1.00] | 0 | 0 / 0 | 0.00 | 12 | 0% |
| dense truth (14) | old prior + all-inputs (917d6b4) | 0.398 [0.20, 0.76] | 8 | 8 / 0 | 0.00 | 6 | 57% |
| dense truth (14) | new prior, no all-inputs | 0.961 [0.63, 1.09] | 1 | 1 / 0 | 0.00 | 7 | 0% |
| dense truth (14) | new prior + all-inputs (my variant) | 0.398 [0.18, 0.76] | 8 | 8 / 0 | 0.00 | 6 | 57% |
| dense truth (14) | q (ee94280) | 0.395 [0.19, 0.77] | 8 | 8 / 0 | 0.00 | 6 | 29% |
| 10+ and dense (56) | v2 (0de6748) | 1.000 [1.00, 1.00] | 2 | 0 / 0 | 0.46 | 40 | 0% |
| 10+ and dense (56) | old prior, no all-inputs (f258d6a) | 1.002 [1.00, 1.01] | 2 | 0 / 0 | 0.48 | 40 | 0% |
| 10+ and dense (56) | old prior + all-inputs (917d6b4) | 0.701 [0.53, 0.91] | 8 | 8 / 2 | 0.00 | 30 | 45% |
| 10+ and dense (56) | new prior, no all-inputs | 0.703 [0.46, 0.94] | 6 | 4 / 0 | 0.93 | 29 | 0% |
| 10+ and dense (56) | new prior + all-inputs (my variant) | 0.512 [0.33, 0.72] | 13 | 11 / 0 | 0.27 | 27 | 34% |
| 10+ and dense (56) | q (ee94280) | 0.526 [0.36, 0.73] | 13 | 11 / 0 | 0.68 | 28 | 21% |
| all (132) | v2 (0de6748) | 1.000 [1.00, 1.00] | 56 | 0 / 0 | 0.27 | 51 | 0% |
| all (132) | old prior, no all-inputs (f258d6a) | 1.008 [1.00, 1.04] | 56 | 0 / 0 | 0.28 | 51 | 0% |
| all (132) | old prior + all-inputs (917d6b4) | 0.878 [0.77, 1.00] | 61 | 8 / 3 | 0.10 | 41 | 21% |
| all (132) | new prior, no all-inputs | 0.814 [0.64, 0.96] | 60 | 7 / 3 | 0.51 | 36 | 0% |
| all (132) | new prior + all-inputs (my variant) | 0.711 [0.57, 0.87] | 67 | 14 / 3 | 0.22 | 34 | 14% |
| all (132) | q (ee94280) | 0.743 [0.58, 0.90] | 66 | 14 / 4 | 0.39 | 35 | 9% |

- Both parts help, about independently (squared error over all cells): the state .871 [.75, .98] under the old prior and .874 [.78, .96] under the new one; the new subset prior .808 [.65, .94] without the state and .810 [.65, .96] with it.
- f8b04d6 limits the scale of the all-inputs state to lam <= 1. Rerun of the 8 sets with p <= 20 (`results/core_linear_gn_dev_f8b04d6_p20.jsonl`), the only ones the limit can reach: the evidence moves by at most .59 nats, only at p = 5; the same answers. That commit also changes the peel search, which was not rerun on the other 124 sets.
- Few terms: only the subset prior moves anything (.90 [.71, 1.08], not established): it adds 1-2 false terms in 3 sets, near-ties of .07-.60 nats, and finds the whole truth in 3 sets where v2 stops early.

### Review of the merged form, aad1952 (branch synthesis: all-inputs state + size prior for purely linear equations)
- Same as the variant on the 132 development sets: MSE / v2 .715 against .711, exact 67 / 67, empty 34 / 34. Best sparse score equal on 120, higher there on 8, higher here on 2 (700621, a real miss of 6.25 nats; 700291, no effect).
- Prior mass of the linear class .4 (enumerated); fast scores exact for moves between the linear and the graph class. Off by up to 14 nats for roots that share a subexpression (inherited, proposals only).
- **Weakness of its prior:** the size prior holds for purely linear equations only. Next to a non-linear root the linear terms pay the old price, so k linear terms alone are 3 (k = 2) to 24 nats (k = 10) cheaper than the same terms plus a root. 36 sets with k = 2, 5, 10 linear terms and one non-linear root (seeds 705,000-705,011, n 200, p 20; `results/core_linear_mixed_dev.jsonl`): root found in 31 with f8b04d6 and in 27 with aad1952, 4 lost and 0 gained (sign test p = .125), mean MSE for k = 2 .020 to .056, for k = 5 .063 to .099, for k = 10 .164 to .162. All 4 lost roots are sin(2x); in each the linear answer scores above the truth, by 1.9 to 7.6 nats, so it is the prior and not the search. The q code prices the linear part next to other roots with the size prior too (`pk`), which avoids this.

### Review of the corrected form, 6e17296 (size prior for the linear part next to a root too)
- Mixed sets (36): root found in 32 (f8b04d6 31, aad1952 27), mean MSE .082 (.082, .106). By k = 2 / 5 / 10: 10 / 11 / 11 roots, MSE .056 / .083 / .106; f8b04d6 12 / 11 / 8 and .020 / .063 / .164. The two sets still lost at k = 2 are near-ties (the truth is .5 and 1.2 nats behind).
- Price: false extra plain terms, 5 in the 11 sets with k = 5 where both find the root and 2 in the 8 with k = 10; f8b04d6 has none.
- 132 linear sets: MSE / v2 .732 [.57, .88] (aad1952 .715), exact 67, empty 34. Two answers changed, both now with a spurious non-linear root on a linear truth (700240, 700330), as f8b04d6 has too.
- Prior mass at most 1.024 before their constant 1.115, so below 1 with it. Fast scores exact for linear, mixed and crossing moves.
- Correction: next to another root the q code (ee94280) charges ONE linear term log(2p / (p + 1)) nats more than v2 (0 at p = 1, .69 for large p), not the same price. 6e17296 keeps v2's price up to the constant -.11.

## Frozen test of the two candidates in the merged code: both FAILED (branch synthesis, notes/synthesis.md part 3)
344 fresh draws, marks fixed beforehand, all marks had to hold. A = merged code without a prior change; B = A + all-inputs state (54e92d5); C = B + size prior for the linear part (8081ba6, reviewed here as 6e17296).

| squared error against A; right | B | C |
|---|---|---|
| many + dense (72) | -19%; 0 -> 16, pass | -21%; 0 -> 17, pass |
| few terms (48) | +.7%; 35 -> 34, pass | -27%; 35 -> 37, pass |
| nearly linear laws (48) | +4.1%; 28 -> 28, fail | +14.7%; 28 -> 28, fail |
| classic (60) | -.1%; 17 -> 17, pass | +5.5%; 17 -> 17, fail |
| random + wide (80) | 0%; 45 -> 44, pass | +8.6%; 45 -> 44, fail |
| linear + one non-linear root (36) | -14%; 13 -> 13, pass | -65%; 13 -> 11, fail |
| all (344, no mark) | -14%; 138 -> 152 | -17%; 138 -> 154 |

- B fails on one draw with p = 1, where the all-inputs state and the ordinary equation are the same function with two scores. My review did not check for that.
- C fails broadly: cheaper linear terms replace ln x by x where both fit. My 36 mixed development sets had no ln root, so they could not show it.
- The linear gain is confirmed on fresh seeds, the harm on nearly linear laws too. Neither prior is adopted.

## linear_only=True (patch, not merged)
`linear_only.patch` fits search-additive 6aac3e1 and b4f682a, infer.py only (+25 / -7 lines); `check_linear_only.py` runs where it is applied. `infer.fast(X, y, linear_only=True)`: normal noise, linear equations only. Prior: size k ~ 1 / ((k + 1)(k + 2)) on 0..p, then a uniform subset, so it sums to 1. k < p: g = N as in the model. k = p is always scored as the all-inputs state (ridge evidence, scale at most unit information), so no equation has two scores (the flaw of arm B). Search: stage 1 of the existing one (greedy path, informed add / delete / swap), no peel, no new sampler.
- Option off: every scored state, constant and chain bit-identical on 13 data sets with f67451a and on 10 with 77a2a7f (normal, lognormal and count data). The tables were made on f67451a; on 77a2a7f all 252 linear_only answers are the same.
- Option on: MAP = enumeration for p <= 9, fast scores = exact, evidence = direct computation; deadlines of 0, .05 and .5 s give a finite answer that carries its prior. Other noise models are refused by an assertion.

132 development sets:

| group | method | MSE / v2 [95%] | exact | +/- v2 | extra terms (sparse answers) | empty | all inputs |
|---|---|---|---|---|---|---|---|
| few, p <= N (16) | L | 1.144 [0.97, 1.50] | 14 | +0 -2 | 0.14 | 0 | 2 |
| few, p <= N (16) | v2 | 1.000 [1.00, 1.00] | 16 | +0 -0 | 0.00 | 0 | 0 |
| few, p <= N (16) | susie | 1.020 [0.97, 1.09] | 16 | +0 -0 | 0.00 | 0 | 0 |
| few, p <= N (16) | lasso | 2.955 [1.85, 5.13] | 2 | +0 -14 | 7.56 | 0 | 0 |
| few, p > N (60) | L | 0.863 [0.63, 1.07] | 40 | +3 -1 | 0.22 | 7 | 0 |
| few, p > N (60) | v2 | 1.000 [1.00, 1.00] | 38 | +0 -0 | 0.17 | 11 | 0 |
| few, p > N (60) | susie | 1.227 [0.88, 1.76] | 34 | +0 -4 | 0.15 | 10 | 0 |
| few, p > N (60) | lasso | 3.236 [2.07, 5.72] | 0 | +0 -38 | 21.23 | 3 | 0 |
| 10+, p <= N (10) | L | 0.594 [0.39, 0.89] | 2 | +0 -0 | 3.50 | 0 | 6 |
| 10+, p <= N (10) | v2 | 1.000 [1.00, 1.00] | 2 | +0 -0 | 2.40 | 1 | 0 |
| 10+, p <= N (10) | susie | 1.524 [0.71, 5.28] | 0 | +0 -2 | 1.20 | 1 | 0 |
| 10+, p <= N (10) | lasso | 0.624 [0.35, 1.21] | 0 | +0 -2 | 33.50 | 0 | 0 |
| 10+, p > N (32) | L | 0.542 [0.30, 0.88] | 3 | +3 -0 | 0.55 | 21 | 3 |
| 10+, p > N (32) | v2 | 1.000 [1.00, 1.00] | 0 | +0 -0 | 0.06 | 27 | 0 |
| 10+, p > N (32) | susie | 0.855 [0.77, 1.03] | 0 | +0 -0 | 0.06 | 23 | 0 |
| 10+, p > N (32) | lasso | 0.579 [0.43, 0.76] | 0 | +0 -0 | 32.75 | 3 | 0 |
| dense truth (14) | L | 0.398 [0.19, 0.77] | 8 | +8 -0 | 0.00 | 6 | 8 |
| dense truth (14) | v2 | 1.000 [1.00, 1.00] | 0 | +0 -0 | 0.00 | 12 | 0 |
| dense truth (14) | susie | 0.666 [0.57, 0.78] | 0 | +0 -0 | 0.00 | 11 | 0 |
| dense truth (14) | lasso | 0.469 [0.26, 0.78] | 3 | +3 -0 | 0.00 | 0 | 0 |
| all (132) | L | 0.714 [0.56, 0.87] | 67 | +14 -3 | 0.40 | 34 | 19 |
| all (132) | v2 | 1.000 [1.00, 1.00] | 56 | +0 -0 | 0.27 | 51 | 0 |
| all (132) | susie | 1.048 [0.87, 1.27] | 50 | +0 -6 | 0.17 | 45 | 0 |
| all (132) | lasso | 1.516 [1.16, 2.18] | 5 | +3 -54 | 21.05 | 6 | 0 |

Linear groups of the frozen test (already seen; error relative to the training median, capped at 1):

| group | method | MSE in (median rule = 1) | change against v2, 90% | MSE beyond | MAE in | exact | extra | empty | all inputs |
|---|---|---|---|---|---|---|---|---|---|
| few (48) | L | 0.1067 | -26.6% [-48%, -8%] | 0.1058 | 0.2099 | 37 | 0.04 | 3 | 0 |
| few (48) | v2 | 0.1454 | +0.0% [+0%, +0%] | 0.1487 | 0.2451 | 35 | 0.00 | 3 | 0 |
| few (48) | susie | 0.1159 | -20.3% [-48%, +18%] | 0.1148 | 0.2262 | 33 | 0.04 | 2 | 0 |
| few (48) | lasso | 0.1166 | -19.8% [-39%, +24%] | 0.1148 | 0.2843 | 2 | 13.35 | 0 | 0 |
| many (40) | L | 0.7030 | -9.0% [-14%, -5%] | 0.7059 | 0.7841 | 1 | 0.22 | 16 | 3 |
| many (40) | v2 | 0.7726 | +0.0% [+0%, +0%] | 0.7790 | 0.8366 | 0 | 0.15 | 22 | 0 |
| many (40) | susie | 0.7106 | -8.0% [-13%, -1%] | 0.7149 | 0.8239 | 0 | 0.03 | 19 | 0 |
| many (40) | lasso | 0.5374 | -30.4% [-37%, -24%] | 0.5376 | 0.6979 | 0 | 27.32 | 5 | 0 |
| dense (32) | L | 0.6018 | -33.8% [-45%, -23%] | 0.6094 | 0.7204 | 16 | 0.00 | 13 | 16 |
| dense (32) | v2 | 0.9093 | +0.0% [+0%, +0%] | 0.9189 | 0.9488 | 0 | 0.00 | 24 | 0 |
| dense (32) | susie | 0.7106 | -21.9% [-27%, -17%] | 0.7125 | 0.8313 | 0 | 0.00 | 25 | 0 |
| dense (32) | lasso | 0.6046 | -33.5% [-43%, -25%] | 0.6116 | 0.7335 | 4 | 0.00 | 2 | 0 |
| all (120) | L | 0.4375 | -21.6% [-28%, -16%] | 0.4401 | 0.5375 | 54 | 0.10 | 32 | 19 |
| all (120) | v2 | 0.5582 | +0.0% [+0%, +0%] | 0.5642 | 0.6299 | 35 | 0.05 | 49 | 0 |
| all (120) | susie | 0.4727 | -15.3% [-20%, -10%] | 0.4742 | 0.5868 | 33 | 0.03 | 46 | 0 |
| all (120) | lasso | 0.3870 | -30.7% [-36%, -25%] | 0.3882 | 0.5420 | 6 | 14.45 | 7 | 0 |

- **Better than v2 and susieR on both benchmarks, but lasso has lower squared error on the frozen groups** (.387 against .438), all of it from 10-40 terms (.537 against .703). Lasso finds the exact equation in 6 of 120 (linear_only 54) and adds 14 false terms on average.
- Few terms, p <= N: 14 of 16 exact, v2 and susieR 16.
- Best sparse score against the SMC of linear.py: equal on 120 of 132, better on 10 (8 of them by more than 1 nat), worse on 2 (700291 by 8.5 nats, no effect; 700621 by 6.3, a miss). No sampler added.
- **Limit: low noise with very few inputs.** The all-inputs state then beats the true sparse equation: p = 3, two true inputs, noise sd .05: 4 of 12; with a near-copy among the inputs 12 of 12, also at p = 6. Not seen at p = 6 or 20 with independent inputs. This follows from the prior as specified; not tuned.
- Median .9 s, slowest 8.2 s of CPU time on this host.

### Repair of the low-noise failure: plan, written before any run
- Cause: the two priors differ in shape, not in size. In the 12 near-copy and 12 independent cases (p = 3, noise sd .05) the largest scale, lam = 1, holds at least 75% of the all-inputs state. The ridge prior shrinks a signal along a high-variance direction less than g = N does, worth up to 23 nats at low noise. With g = N for the full set too, the truth leads by at least 1.4 nats in all 24.
- Form 2, the only alternative tried: the full set gets g = N wherever that is defined (p < N - 1, full rank), the ridge state only elsewhere. Adopted only if the low-noise failure goes away and the MSE over the 132 development sets rises by at most 2%; otherwise form 1 stays and the docstring states the limit.
- Fresh check of the form that remains, with v2, susieR and lasso: core_linear.py `sim`, 60 of the 69 cells (`np.random.default_rng(712).permutation(69)[:60]`), one draw each, seed 712,000 + 10 x cell index. 711,000-711,682 were used by block 2. Reported: exact, MSE, MAE; no mark.

### Outcome: form 2 not adopted, form 1 stays with its limit in the docstring
Low noise, N = 100, 12 draws per case (exact in form 1 -> form 2; error of the answer in units of the noise variance; the true subset has .02-.04):

| case (two true inputs) | noise sd | exact | error |
|---|---|---|---|
| p = 3, independent | .05 | 8 -> 12 | .066 -> .042 |
| p = 3, independent | .005 | 8 -> 12 | 2.18 -> .042 |
| p = 3, near-copy | .05 | 0 -> 12 | .28 -> .035 |
| p = 3, near-copy | .005 | 0 -> 12 | 25.1 -> .035 |
| p = 6, near-copy | .05 | 0 -> 12 | .30 -> .025 |
| p = 6, near-copy | .005 | 0 -> 12 | 25.0 -> .025 |

p = 6 independent and p = 20 with 3 true inputs: 12 of 12 in both forms; p = 20 with 10 true inputs and a near-copy: 10 -> 12, error .25 -> .13 at sd .05. At sd .5 and p = 3 form 2 is worse with independent inputs (12 -> 10) and better with a near-copy (4 -> 8).

Form 2 cures the failure but costs 10.5% MSE on the 132 development sets (limit 2%), so it is not adopted:

| group | form 2 / form 1, MSE [95%] | exact 1 -> 2 | empty 1 -> 2 | all inputs 1 -> 2 | changed |
|---|---|---|---|---|---|
| dev, all (132) | 1.105 [1.03, 1.22] | 67 -> 61 | 34 -> 34 | 19 -> 8 | 15 |
| dev, few (76) | 1.002 [1.00, 1.01] | 54 -> 54 | 7 -> 7 | 2 -> 2 | 2 |
| dev, 10+ (42) | 1.099 [1.00, 1.25] | 5 -> 5 | 21 -> 21 | 9 -> 4 | 5 |
| dev, dense (14) | 1.900 [1.11, 3.40] | 8 -> 2 | 6 -> 6 | 8 -> 2 | 8 |
| frozen few (48) | 1.000 [1.00, 1.00] | 37 -> 37 | 3 -> 3 | 0 -> 0 | 0 |
| frozen many (40) | 1.000 [1.00, 1.00] | 1 -> 1 | 16 -> 16 | 3 -> 3 | 0 |
| frozen dense (32) | 1.139 [1.04, 1.29] | 16 -> 10 | 13 -> 14 | 16 -> 10 | 10 |
| frozen dense, p < N - 1 (11) | 2.124 [1.40, 3.25] | 10 -> 4 | 1 -> 2 | 10 -> 4 | 10 |
| frozen all (120) | 1.051 [1.01, 1.10] | 54 -> 48 | 32 -> 33 | 19 -> 13 | 10 |

### Fresh check of form 1 (60 draws announced above, one per cell; one of them without signal counts only under "all")

| group | method | MSE (median rule = 1) | MAE | MSE / v2, geometric mean [95%] | exact | + / - against linear_only | false terms, sparse answers | empty | all inputs |
|---|---|---|---|---|---|---|---|---|---|
| few (s <= 5) (33) | linear_only | 0.1718 | 0.2701 | 1.085 [0.99, 1.23] | 24 | 0 / 0 | 0.25 | 5 | 1 |
| few (s <= 5) (33) | v2 | 0.1648 | 0.2589 | 1.000 [1.00, 1.00] | 26 | 2 / 0 | 0.06 | 5 | 0 |
| few (s <= 5) (33) | susie | 0.2439 | 0.3460 | 1.625 [1.14, 2.50] | 22 | 2 / 4 | 0.06 | 8 | 0 |
| few (s <= 5) (33) | lasso | 0.2021 | 0.3736 | 3.760 [2.65, 5.24] | 1 | 0 / 23 | 17.88 | 1 | 0 |
| few, p <= N (8) | linear_only | 0.0111 | 0.0945 | 0.966 [0.90, 1.00] | 8 | 0 / 0 | 0.00 | 0 | 1 |
| few, p <= N (8) | v2 | 0.0113 | 0.0959 | 1.000 [1.00, 1.00] | 8 | 0 / 0 | 0.00 | 0 | 0 |
| few, p <= N (8) | susie | 0.0527 | 0.1575 | 1.568 [0.92, 4.15] | 7 | 0 / 1 | 0.00 | 0 | 0 |
| few, p <= N (8) | lasso | 0.0319 | 0.1652 | 3.107 [1.83, 5.36] | 1 | 0 / 7 | 7.38 | 0 | 0 |
| few, p > N (25) | linear_only | 0.2233 | 0.3263 | 1.126 [1.00, 1.33] | 16 | 0 / 0 | 0.32 | 5 | 0 |
| few, p > N (25) | v2 | 0.2140 | 0.3110 | 1.000 [1.00, 1.00] | 18 | 2 / 0 | 0.08 | 5 | 0 |
| few, p > N (25) | susie | 0.3050 | 0.4063 | 1.644 [1.12, 2.57] | 15 | 2 / 3 | 0.08 | 8 | 0 |
| few, p > N (25) | lasso | 0.2565 | 0.4404 | 3.997 [2.64, 5.93] | 0 | 0 / 16 | 21.24 | 1 | 0 |
| 10+ terms (19) | linear_only | 0.6052 | 0.7022 | 0.593 [0.36, 0.87] | 3 | 0 / 0 | 1.31 | 9 | 3 |
| 10+ terms (19) | v2 | 0.7599 | 0.8329 | 1.000 [1.00, 1.00] | 1 | 0 / 2 | 0.84 | 11 | 0 |
| 10+ terms (19) | susie | 0.6861 | 0.8037 | 1.065 [0.81, 1.71] | 0 | 0 / 3 | 0.53 | 11 | 0 |
| 10+ terms (19) | lasso | 0.4926 | 0.6568 | 0.648 [0.49, 0.94] | 0 | 0 / 3 | 42.11 | 2 | 0 |
| dense (7) | linear_only | 0.4467 | 0.6179 | 0.325 [0.18, 0.62] | 5 | 0 / 0 | 0.00 | 2 | 5 |
| dense (7) | v2 | 0.9892 | 0.9951 | 1.000 [1.00, 1.00] | 0 | 0 / 5 | 0.00 | 7 | 0 |
| dense (7) | susie | 0.6492 | 0.8016 | 0.639 [0.56, 0.74] | 0 | 0 / 5 | 0.00 | 5 | 0 |
| dense (7) | lasso | 0.5209 | 0.6810 | 0.407 [0.23, 0.71] | 3 | 0 / 2 | 0.00 | 0 | 0 |
| all (60) | linear_only | 0.3549 | 0.4597 | 0.777 [0.63, 0.94] | 33 | 0 / 0 | 0.57 | 17 | 9 |
| all (60) | v2 | 0.4634 | 0.5389 | 1.000 [1.00, 1.00] | 28 | 2 / 7 | 0.30 | 24 | 0 |
| all (60) | susie | 0.4438 | 0.5550 | 1.271 [1.00, 1.67] | 23 | 2 / 12 | 0.20 | 25 | 0 |
| all (60) | lasso | 0.3446 | 0.5096 | 1.666 [1.20, 2.33] | 4 | 0 / 29 | 23.35 | 3 | 0 |

Mean MSE of linear_only relative to v2 .77 [.63, .89], susieR .80 [.65, .93], lasso 1.03 [.89, 1.17].

## 28 real sets (new code with 200 s; stored rows of the others with 600 s)
| mean / median error, median predictor = 1 | new | v2 | ridge | lasso | susieR | TabPFN | boosting |
|---|---|---|---|---|---|---|---|
| in range | .570 / .579 | .616 / .660 | .704 / .716 | .715 / .719 | .735 / .725 | .470 / .423 | .561 / .581 |
| extrapolation | 8.69 / .597 | 1.21 / .702 | 1.38 / .670 | .79 / .668 | .73 / .676 | .54 / .533 | .64 / .608 |

14 linear and 14 non-linear answers. In range against v2: 7 sets more than 5% better, 1 worse (auto_mpg). The extrapolation mean is ruined by two exp-output equations with non-linear roots: uci_yacht (212.6; v2 2.07) and house_16H (8.1; v2 .74). They come from the non-linear search, not from the linear part. Yacht: -70.3 / (.234 + x2 - x6) and -78.5 ln(x2 - x6) cancel in range and not outside it; both are finite on the training box, so a finiteness condition does not reject them. House_16H: the plain term 27.5 x10 under exp, at up to 15 times the training range. v2 is an earlier version here, so part of the difference is the speed merge.

## No harm on the earlier suites (93ed91d, 1 bit; the q version was not run on these)
- Classic, seed 0: 72 of 80 strict and 71 of 80 with the domain rule, the same as v2; no linear answers.
- Random draws 4,000-4,059 (243 s per draw): 42 answered, v2 39. The same verdict on all 39 that both answer (17 strict, 18 with the rule). No draw is lost; 18 have no answer in either.

## The same check for three versions: 1 bit (93ed91d), q (ee94280), v2 (0de6748)
Same limits for all (real sets 200 s, the others 243 s per task including the baselines). **The scale mismatch (first item under Limits) is still in both new versions; this has to be repeated once with the final combination.**

| | 1 bit | q | v2 |
|---|---|---|---|
| 28 real sets, in range, mean / median error | .570 / .579 | .570 / .579 | .573 / .595 |
| extrapolation, mean / median | 8.69 / .597 | 8.69 / .603 | 1.14 / .628 |
| real sets with a linear answer | 14 | 14 | 4 |
| classic seed 0, strict / rule, of 80 | 72 / 71 | 72 / 71 | 72 / 71 |
| random draws answered, of 60; strict / rule | 42; 19 / 20 | 42; 19 / 20 | 43; 20 / 22 |
| the 41 draws answered by all: strict / rule | 19 / 20 | 19 / 20 | 19 / 20 |

- q gives the same linear / non-linear decision as 1 bit on all 28 real sets; errors differ on 2 (auto_mpg .537 against .520, energy_efficiency .064 against .059 in range, .071 against .133 in extrapolation).
- Against v2 at the same speed, the in-range gain on real sets is only 2% (geometric mean); the larger gap in the table above came from an older v2.
- Linear answers where v2 is not linear: 10 real sets and random draws 4009, 4014, 4019 (non-linear truths, wrong in all three versions). This is the direction the scale mismatch pushes.
- Draw 4023 is solved by v2 and missing for the new code: 245 s against 226 s in total, limit 243 s. Without the limit all three give the same correct answer.
- v2's extrapolation score on yacht is the fallback 1.000, because its prediction is not finite there.

## Limits
- **The finiteness condition does not repair seed 710242.** The answer has ln(2.898 + x265), finite on the training range (minimum -2.90) and not finite at 3 test points below it (-3.07, -3.05, -2.98). The condition covers the training range only. After adding it, classic seed 0 is unchanged (72 / 71, all 80 answers the same).
- **Open: two scale rules.** The linear part averages over slab scales tau in TAU (g = N tau), non-linear graphs use g = N. At low noise the same equation scores very differently (nguyen7 "x1": 88.9 as a graph, 175.8 in the linear part, found on another branch), a head start of tens of nats for linear answers. Not to be merged into a non-linear search before one rule holds for both. Classic seed 0 is not affected (no linear answers). Real sets: 14 linear answers, v2 (stored, older version) is non-linear in 11 of them; in range v2 is more than 3% better in 3 of these (abalone, auto_mpg, BNG_breastTumor), worse in 3 (SWD, ERA, no2).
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

Fresh block 2, all three candidates:

| group (runs) | method | error | error / v2 [95%] | exact | gained, lost against v2, sign test p | extra terms, sparse answers | dense | empty |
|---|---|---|---|---|---|---|---|---|
| s <= 5 (114) | 1 bit | 0.935 | 1.021 [0.92, 1.12] | 75 | 5, 11, 0.210 | 0.23 | 17% | 4 |
| s <= 5 (114) | q | 0.915 | 0.998 [0.91, 1.08] | 80 | 5, 6, 1.000 | 0.21 | 0% | 12 |
| s <= 5 (114) | v2 | 0.916 | 1.000 [1.00, 1.00] | 81 | 0, 0, 1.000 | 0.14 | 0% | 15 |
| s <= 5 (114) | susieR | 1.039 | 1.134 [1.02, 1.30] | 73 | 0, 8, 0.008 | 0.14 | 0% | 15 |
| s <= 5 (114) | lasso | 1.643 | 1.794 [1.50, 2.21] | 3 | 0, 78, 0.000 | 19.71 | 0% | 1 |
| s <= 5 (114) | 1 bit averaged | 0.940 | 1.026 [0.96, 1.13] | - | - | nan | 100% | 0 |
| s <= 5 (114) | q averaged | 0.918 | 1.002 [0.92, 1.10] | - | - | nan | 100% | 0 |
| s <= 5, p > n (90) | 1 bit | 0.915 | 1.016 [0.90, 1.12] | 55 | 5, 9, 0.424 | 0.26 | 16% | 4 |
| s <= 5, p > n (90) | q | 0.899 | 0.998 [0.88, 1.10] | 58 | 5, 6, 1.000 | 0.24 | 0% | 12 |
| s <= 5, p > n (90) | v2 | 0.900 | 1.000 [1.00, 1.00] | 59 | 0, 0, 1.000 | 0.16 | 0% | 15 |
| s <= 5, p > n (90) | susieR | 1.049 | 1.165 [1.02, 1.40] | 51 | 0, 8, 0.008 | 0.16 | 0% | 15 |
| s <= 5, p > n (90) | lasso | 1.630 | 1.810 [1.48, 2.35] | 0 | 0, 59, 0.000 | 21.73 | 0% | 1 |
| s <= 5, p > n (90) | 1 bit averaged | 0.915 | 1.017 [0.92, 1.14] | - | - | nan | 100% | 0 |
| s <= 5, p > n (90) | q averaged | 0.892 | 0.991 [0.89, 1.10] | - | - | nan | 100% | 0 |
| s <= 5, p <= n (24) | 1 bit | 1.015 | 1.037 [0.99, 1.11] | 20 | 0, 2, 0.500 | 0.11 | 21% | 0 |
| s <= 5, p <= n (24) | q | 0.976 | 0.997 [0.98, 1.02] | 22 | 0, 0, 1.000 | 0.08 | 0% | 0 |
| s <= 5, p <= n (24) | v2 | 0.979 | 1.000 [1.00, 1.00] | 22 | 0, 0, 1.000 | 0.08 | 0% | 0 |
| s <= 5, p <= n (24) | susieR | 1.005 | 1.027 [0.98, 1.12] | 22 | 0, 0, 1.000 | 0.08 | 0% | 0 |
| s <= 5, p <= n (24) | lasso | 1.696 | 1.733 [1.38, 2.35] | 3 | 0, 19, 0.000 | 12.12 | 0% | 0 |
| s <= 5, p <= n (24) | 1 bit averaged | 1.037 | 1.060 [0.98, 1.20] | - | - | nan | 100% | 0 |
| s <= 5, p <= n (24) | q averaged | 1.023 | 1.045 [0.98, 1.17] | - | - | nan | 100% | 0 |
| s >= 10, not dense (69) | 1 bit | 0.935 | 0.728 [0.63, 0.85] | 5 | 0, 2, 0.500 | 1.10 | 70% | 8 |
| s >= 10, not dense (69) | q | 1.044 | 0.813 [0.71, 0.91] | 5 | 0, 2, 0.500 | 1.34 | 19% | 32 |
| s >= 10, not dense (69) | v2 | 1.284 | 1.000 [1.00, 1.00] | 7 | 0, 0, 1.000 | 0.64 | 0% | 40 |
| s >= 10, not dense (69) | susieR | 1.352 | 1.052 [0.91, 1.30] | 0 | 0, 7, 0.016 | 0.43 | 0% | 35 |
| s >= 10, not dense (69) | lasso | 1.031 | 0.802 [0.71, 0.94] | 0 | 0, 7, 0.016 | 44.43 | 0% | 3 |
| s >= 10, not dense (69) | 1 bit averaged | 0.914 | 0.711 [0.62, 0.82] | - | - | nan | 100% | 0 |
| s >= 10, not dense (69) | q averaged | 0.941 | 0.733 [0.64, 0.85] | - | - | nan | 100% | 0 |
| dense truths (21) | 1 bit | 1.012 | 0.565 [0.42, 0.74] | 19 | 19, 0, 0.000 | 0.00 | 90% | 2 |
| dense truths (21) | q | 1.099 | 0.614 [0.42, 0.85] | 12 | 12, 0, 0.000 | 0.00 | 29% | 9 |
| dense truths (21) | v2 | 1.791 | 1.000 [1.00, 1.00] | 0 | 0, 0, 1.000 | 0.00 | 0% | 19 |
| dense truths (21) | susieR | 1.469 | 0.820 [0.75, 0.89] | 0 | 0, 0, 1.000 | 0.00 | 0% | 17 |
| dense truths (21) | lasso | 1.177 | 0.657 [0.49, 0.87] | 8 | 8, 0, 0.008 | 0.00 | 0% | 2 |
| dense truths (21) | 1 bit averaged | 1.010 | 0.564 [0.43, 0.73] | - | - | nan | 100% | 0 |
| dense truths (21) | q averaged | 1.121 | 0.626 [0.44, 0.84] | - | - | nan | 100% | 0 |
| s >= 10 + dense (90) | 1 bit | 0.952 | 0.686 [0.60, 0.79] | 24 | 19, 2, 0.000 | 1.00 | 74% | 10 |
| s >= 10 + dense (90) | q | 1.057 | 0.761 [0.66, 0.86] | 17 | 12, 2, 0.013 | 1.06 | 21% | 41 |
| s >= 10 + dense (90) | v2 | 1.388 | 1.000 [1.00, 1.00] | 7 | 0, 0, 1.000 | 0.49 | 0% | 59 |
| s >= 10 + dense (90) | susieR | 1.378 | 0.993 [0.89, 1.20] | 0 | 0, 7, 0.016 | 0.33 | 0% | 52 |
| s >= 10 + dense (90) | lasso | 1.063 | 0.766 [0.68, 0.89] | 8 | 8, 7, 1.000 | 34.07 | 0% | 5 |
| s >= 10 + dense (90) | 1 bit averaged | 0.935 | 0.674 [0.59, 0.77] | - | - | nan | 100% | 0 |
| s >= 10 + dense (90) | q averaged | 0.980 | 0.706 [0.61, 0.81] | - | - | nan | 100% | 0 |
| near-copies (6) | 1 bit | 1.227 | 0.948 [0.82, 1.14] | 0 | 0, 0, 1.000 | 3.00 | 50% | 0 |
| near-copies (6) | q | 1.195 | 0.923 [0.83, 1.05] | 0 | 0, 0, 1.000 | 7.20 | 17% | 0 |
| near-copies (6) | v2 | 1.294 | 1.000 [1.00, 1.00] | 0 | 0, 0, 1.000 | 5.67 | 0% | 0 |
| near-copies (6) | susieR | 1.187 | 0.917 [0.86, 0.99] | 0 | 0, 0, 1.000 | 3.50 | 0% | 0 |
| near-copies (6) | lasso | 1.218 | 0.941 [0.61, 1.56] | 0 | 0, 0, 1.000 | 54.67 | 0% | 0 |
| near-copies (6) | 1 bit averaged | 0.986 | 0.762 [0.60, 0.94] | - | - | nan | 100% | 0 |
| near-copies (6) | q averaged | 0.992 | 0.767 [0.59, 0.96] | - | - | nan | 100% | 0 |
| AR .9 (57) | 1 bit | 0.986 | 0.877 [0.76, 1.03] | 15 | 1, 4, 0.375 | 0.74 | 53% | 3 |
| AR .9 (57) | q | 1.024 | 0.912 [0.79, 1.05] | 17 | 1, 2, 1.000 | 1.00 | 12% | 12 |
| AR .9 (57) | v2 | 1.123 | 1.000 [1.00, 1.00] | 18 | 0, 0, 1.000 | 0.44 | 0% | 14 |
| AR .9 (57) | susieR | 1.147 | 1.021 [0.89, 1.24] | 16 | 0, 2, 0.500 | 0.40 | 0% | 15 |
| AR .9 (57) | lasso | 1.207 | 1.075 [0.86, 1.47] | 0 | 0, 18, 0.000 | 25.93 | 0% | 1 |
| AR .9 (57) | 1 bit averaged | 0.931 | 0.829 [0.72, 1.00] | - | - | nan | 100% | 0 |
| AR .9 (57) | q averaged | 0.941 | 0.838 [0.72, 0.98] | - | - | nan | 100% | 0 |
| no signal (3) | 1 bit | 1.000 | 1.000 [1.00, 1.00] | 3 | 0, 0, 1.000 | 0.00 | 0% | 3 |
| no signal (3) | q | 1.000 | 1.000 [1.00, 1.00] | 3 | 0, 0, 1.000 | 0.00 | 0% | 3 |
| no signal (3) | v2 | 1.000 | 1.000 [1.00, 1.00] | 3 | 0, 0, 1.000 | 0.00 | 0% | 3 |
| no signal (3) | susieR | 1.000 | 1.000 [1.00, 1.00] | 3 | 0, 0, 1.000 | 0.00 | 0% | 3 |
| no signal (3) | lasso | 1.000 | 1.000 [1.00, 1.00] | 3 | 0, 0, 1.000 | 0.00 | 0% | 3 |
| no signal (3) | 1 bit averaged | 1.038 | 1.038 [1.00, 1.45] | - | - | nan | 100% | 0 |
| no signal (3) | q averaged | 0.994 | 0.994 [0.95, 1.00] | - | - | nan | 100% | 0 |
| all (207) | 1 bit | 0.944 | 0.859 [0.79, 0.94] | 102 | 24, 13, 0.099 | 0.37 | 42% | 17 |
| all (207) | q | 0.975 | 0.887 [0.81, 0.95] | 100 | 17, 8, 0.108 | 0.53 | 9% | 56 |
| all (207) | v2 | 1.099 | 1.000 [1.00, 1.00] | 91 | 0, 0, 1.000 | 0.29 | 0% | 77 |
| all (207) | susieR | 1.174 | 1.069 [0.99, 1.19] | 76 | 0, 15, 0.000 | 0.22 | 0% | 70 |
| all (207) | lasso | 1.350 | 1.229 [1.06, 1.45] | 14 | 8, 85, 0.000 | 25.67 | 0% | 9 |
| all (207) | 1 bit averaged | 0.939 | 0.855 [0.79, 0.94] | - | - | nan | 100% | 0 |
| all (207) | q averaged | 0.946 | 0.861 [0.79, 0.94] | - | - | nan | 100% | 0 |
