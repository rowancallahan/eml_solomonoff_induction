# Products, ratios, powers, low polynomials, interactions (branch core-poly)

Benchmark `core_poly.py`, tables `core_report.py`, checks `check_core.py`. Development data, seeds 720,000-720,215 used so far.

## Benchmark
- 36 cells: 18 forms, each alone and with 1-3 linear terms. N in {50, 200, 1000, 5000}, p in {inputs of the truth, 10, 50}, SNR in {2, 5, 20}, normal and lognormal noise, balanced. Random coefficients; every term has sd U(.5, 1.5).
- exact, the same rule for every method: the model expands to the true monomials, or its refit equals the noise-free truth to 1e-6 with no more terms than the truth and no constant near 0.
- Errors are relative to predicting median(y_train), on noise-free targets, capped at 1; no answer = 1. `ex` moves the true inputs 40% of their range beyond the box.
- visible: every true term has |t| >= 4 in the OLS fit of the true form. The others can hardly be recovered by any method.
- Budget 120 s x host factor.

## Why v2 fails (first block, 108 sets, 7f6ec0d)
`python core_report.py classes results/core_v2.jsonl`: 36 exact, 31 unfinished within 120 s, 19 prior, 18 likelihood (tie or worse), 4 search. Of the 72 misses 51 are visible.
- N <= 200: the prior. A term costs its own code, so a full quadratic in 3-5 inputs scores 19 to 113 nats below the pick.
- N >= 1000: time. Any square, cube or product of 3 inputs started the full search.
- My development runs shared the CPU with part of this run (at low priority), so v2's times are somewhat pessimistic.

## Changes in the search (the target is unchanged)
**Item 1 was not adopted** (section "The one screen against units + factor screen"): the code of this branch uses `units`, `factors` and the pair loop again; the one screen is at commit 2d6bb5e.
1. **One screen** (`screen`): products a * b scored by their gain next to given columns, minus bits. a, b: one-input functions, b also a library tree; for p <= 50 also three powers of inputs. Replaces the pair loop, `units` and the factor screen f438a70.
2. The first, cheap phase covers all products of powers.
3. Chains start at a local optimum (`climb`, best-neighbour steps).
4. Deeper terms are also tried next to the linear part and next to a linear term in every input (top 0).
5. Pool screening and pre-fitting of pool constants on at most 500 rows.

One tree per monomial: products of powers in another factor order are no longer separate states.
Sampler checks (kraft, pathcheck, kernelcheck, mixcheck, deepcheck) pass with the group code off and on. deepcheck needed a repair: it cleared a cache that 0de6748 had removed.

### Settings of the screen (108 sets of the first block, 40 fair_term laws with noise seed 0)
| next to | bits subtracted | true term among the best 60 | best exact score within 1 nat of the best option: core / fair |
|---|---|---|---|
| current fit | no | 41 / 108 | 62 / 108, 27 / 40 |
| current fit | yes | 69 / 108 | 90 / 108, 38 / 40 |
| a linear term in every input | no | 48 / 108 | 57 / 108, 21 / 40 |
| a linear term in every input | yes | 88 / 108 | 92 / 108, 35 / 40 |
| both | yes | 91 / 108 | 105 / 108, 40 / 40 |

Used: both, bits subtracted. "Both" has 120 entries instead of 60, so part of its lead is size.

### fair_term against the factor screen f438a70
Criterion set beforehand: exact count not worse.
- Noise seeds 1, 2 (80 runs): 43 against 44. **Missed by one.** The lost run (Planck) was a driver fault: the term was ranked first but never tried next to a linear part. Change 4 repairs it and was made after seeing this run, so these 80 runs are no longer unseen.
- New noise seeds 3, 4 (80 runs): 44 against 45. **Missed by one again.** Median MSE 9.8e-5 against 9.9e-5, median 17.7 s against 23.0 s; the final score is lower by more than .5 nat on 5 runs and higher on 5.
- The coordinating session accepted this as a tie. That is a judgement, not a pass of the criterion.

pumadyn32nh (smoke test): x16 * cos(x5) is ranked first and is the fitted equation; relative MAE .663 in range.

## Group code (a prior change, off by default: `GROUP=1`)
The monomials of a model are coded as a set: number of active inputs uniform on 0..p, which ones, highest degree, a size per degree, a subset. Mixed 1/2 : 1/2 with the per-tree code, so no model loses more than .7 nats. Kraft sum by enumeration: .875 (p = 1, degree 4), .873 (p = 2, degree 4), .743 (p = 3, degree 2).

## Three arms on 108 new sets (seeds 720,108-720,215)
None of these sets was used for a choice. Same 120 s x 1.43, interleaved, 4 fits in parallel. base = 0de6748; screen = the search changes above; screen + group = the same with `GROUP=1`.

108 data sets

| arm | MSE in: median, capped mean | MSE ex: median, capped mean | MAE in | MAE ex | exact | exact, visible | extra terms: runs, total | median nodes | no answer | s: median, max |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.00069, 0.0873 | 0.0027, 0.1808 | 0.027, 0.1473 | 0.057, 0.2397 | 51/108 | 51/92 | 8, 15 | 6 | 0 | 30, 126 |
| screen | 0.00031, 0.0582 | 0.00065, 0.1088 | 0.018, 0.1003 | 0.024, 0.1689 | 71/108 | 71/92 | 0, 0 | 6 | 2 | 16, 179 |
| screen+group | 0.00027, 0.0218 | 0.00043, 0.0493 | 0.016, 0.0634 | 0.021, 0.1069 | 84/108 | 83/92 | 2, 3 | 6 | 0 | 16, 133 |

| b against a | capped mean MSE in, b / a | capped mean MSE ex, b / a | exact b - a | exact only b / only a (McNemar p) | MSE in lower / higher by > 5% (sign test p) |
|---|---|---|---|---|---|
| screen against base | 0.67 [0.36, 1.11] | 0.60 [0.40, 0.86] | +20 [12, 28] | 23 / 3 (p = 8.8e-05) | 28 / 9 (p = 0.0026) |
| screen+group against base | 0.25 [0.11, 0.44] | 0.27 [0.15, 0.43] | +33 [25, 41] | 33 / 0 (p = 2.3e-10) | 38 / 5 (p = 2.5e-07) |
| screen+group against screen | 0.37 [0.18, 0.69] | 0.45 [0.25, 0.72] | +13 [7, 19] | 14 / 1 (p = 0.00098) | 22 / 6 (p = 0.0037) |

| form | n | base: exact, MSE in, MAE in (capped means) | screen: exact, MSE in, MAE in (capped means) | screen+group: exact, MSE in, MAE in (capped means) |
|---|---|---|---|---|
| product | 12 | 7, 0.1899, 0.230 | 9, 0.0235, 0.068 | 10, 0.0362, 0.079 |
| ratio | 18 | 8, 0.1176, 0.205 | 14, 0.0285, 0.078 | 14, 0.0174, 0.064 |
| power | 12 | 6, 0.0707, 0.104 | 8, 0.0019, 0.023 | 10, 0.0019, 0.022 |
| poly | 18 | 7, 0.0006, 0.018 | 11, 0.0004, 0.015 | 14, 0.0003, 0.014 |
| quad | 24 | 4, 0.0931, 0.207 | 11, 0.1474, 0.214 | 16, 0.0275, 0.098 |
| sparsequad | 6 | 3, 0.3074, 0.357 | 2, 0.3031, 0.347 | 4, 0.1360, 0.176 |
| interaction | 18 | 16, 0.0050, 0.043 | 16, 0.0058, 0.048 | 16, 0.0056, 0.045 |

- An error interval is a 90% bootstrap over data sets. "Extra terms" counts models with more roots than the truth, not every false term.
- Search changes: 20 more exact. In extrapolation the capped mean MSE falls by 40%; in range by 33%, with an interval that includes no change.
- Two `screen` fits ran 150 s and 179 s, past the 138 s tolerance, and count as failures (error 1). The deadline is not checked inside the new code (`climb`, `screen`); open defect. Not counting them as failures, the in-range capped mean MSE is .0873 / .0398 / .0218.
- Three sets are lost by `screen` against base: in 720126 and 720158 the wrong pick has the higher score, in 720154 it has the lower one (search).
- The group code lowers the in-range capped mean MSE by 63% beyond the search changes (45% without the lateness penalty), far more than the 5% asked for. It is a prior change and stays off until the owner approves it.

## The one screen against units + factor screen (same 108 sets)
Rule set beforehand by the coordinating session: swap if the one screen has at most 2 fewer exact answers and at most 5% higher error. **Not met: 4 fewer, 48% higher in-range capped mean MSE. No swap.**
The comparison arm is the code of 2d6bb5e with only the screens swapped back (`units` of abc599f, `factors` of f438a70, the old pair loop). It ran after the other three arms, not interleaved with them, with 4 fits in parallel as well.

108 data sets

| arm | MSE in: median, capped mean | MSE ex: median, capped mean | MAE in | MAE ex | exact | exact, visible | extra terms: runs, total | median nodes | no answer | s: median, max |
|---|---|---|---|---|---|---|---|---|---|---|
| units+factors | 0.00025, 0.0394 | 0.00054, 0.0733 | 0.016, 0.0817 | 0.022, 0.1347 | 75/108 | 75/92 | 0, 0 | 6 | 0 | 21, 130 |
| screen | 0.00031, 0.0582 | 0.00065, 0.1088 | 0.018, 0.1003 | 0.024, 0.1689 | 71/108 | 71/92 | 0, 0 | 6 | 2 | 16, 179 |

| b against a | capped mean MSE in, b / a | capped mean MSE ex, b / a | exact b - a | exact only b / only a (McNemar p) | MSE in lower / higher by > 5% (sign test p) |
|---|---|---|---|---|---|
| screen against units+factors | 1.48 [1.01, 2.54] | 1.48 [1.14, 2.08] | -4 [-8, -1] | 0 / 4 (p = 0.12) | 5 / 7 (p = 0.77) |

| form | n | units+factors: exact, MSE in, MAE in (capped means) | screen: exact, MSE in, MAE in (capped means) |
|---|---|---|---|
| product | 12 | 9, 0.0235, 0.068 | 9, 0.0235, 0.068 |
| ratio | 18 | 14, 0.0285, 0.078 | 14, 0.0285, 0.078 |
| power | 12 | 8, 0.0019, 0.023 | 8, 0.0019, 0.023 |
| poly | 18 | 13, 0.0005, 0.016 | 11, 0.0004, 0.015 |
| quad | 24 | 12, 0.0625, 0.130 | 11, 0.1474, 0.214 |
| sparsequad | 6 | 3, 0.3030, 0.345 | 2, 0.3031, 0.347 |
| interaction | 18 | 16, 0.0058, 0.048 | 16, 0.0058, 0.048 |

- Without the lateness penalty the in-range capped mean MSE is equal (.0394 / .0398); in extrapolation the one screen is still 28% higher (.0733 / .0941). It failed the count of exact answers either way.
- The 4 lost sets: in 720134, 720154 and 720207 its pick has the higher score (by .3 to 1.4 nats) than the right equation, in 720158 the lower one by 8 nats (search). Why the one screen overruns the deadline in two sets and units + factors does not is not known.

## Other packages on the same 108 sets (720,108-720,215)
Run by other sessions with this benchmark's data and scoring, 120 s x their host factor: Operon (grid-v2-wide 550e954), BMS, lasso on degree-2 features and susieR on degree-2 features (grid-linear eb812c9), PySR (grid-pysr-a 7eccf99; its default choice from the front and that branch's own rule `pysr_pick`).

| arm | MSE in: median, capped mean | MSE ex: median, capped mean | MAE in | MAE ex | exact | exact, visible | extra terms: runs, total | median nodes | no answer | s: median, max |
|---|---|---|---|---|---|---|---|---|---|---|
| v2+speed | 0.00069, 0.0873 | 0.0027, 0.1808 | 0.027, 0.1473 | 0.057, 0.2397 | 51/108 | 51/92 | 8, 15 | 6 | 0 | 30, 126 |
| units+factors | 0.00025, 0.0394 | 0.00054, 0.0733 | 0.016, 0.0817 | 0.022, 0.1347 | 75/108 | 75/92 | 0, 0 | 6 | 0 | 21, 130 |
| operon | 0.00088, 0.0506 | 0.0039, 0.1311 | 0.031, 0.1077 | 0.048, 0.1944 | 37/108 | 37/92 | 0, 0 | 0 | 0 | 120, 120 |
| pysr (default pick) | 0.014, 0.0888 | 0.045, 0.2581 | 0.11, 0.1903 | 0.2, 0.3462 | 31/108 | 31/92 | 0, 0 | 0 | 0 | 124, 131 |
| pysr (pysr_pick) | 0.0021, 0.0598 | 0.011, 0.1859 | 0.05, 0.1313 | 0.092, 0.2560 | 49/108 | 49/92 | 0, 0 | 0 | 0 | 124, 131 |
| bms | 0.077, 0.2133 | 0.077, 0.4040 | 0.27, 0.3405 | 0.26, 0.4581 | 24/108 | 24/92 | 0, 0 | 0 | 0 | 120, 122 |
| lasso2 | 0.012, 0.0904 | 0.018, 0.2298 | 0.11, 0.1983 | 0.12, 0.3060 | 8/108 | 8/92 | 0, 0 | 0 | 0 | 0, 51 |
| susier2 | 0.047, 0.1593 | 0.11, 0.3593 | 0.21, 0.2839 | 0.31, 0.4435 | 33/108 | 33/92 | 0, 0 | 0 | 3 | 2, 218 |

| form | n | v2+speed: exact, MSE in, MAE in (capped means) | units+factors: exact, MSE in, MAE in (capped means) | operon: exact, MSE in, MAE in (capped means) | pysr (default pick): exact, MSE in, MAE in (capped means) | pysr (pysr_pick): exact, MSE in, MAE in (capped means) | bms: exact, MSE in, MAE in (capped means) | lasso2: exact, MSE in, MAE in (capped means) | susier2: exact, MSE in, MAE in (capped means) |
|---|---|---|---|---|---|---|---|---|---|
| product | 12 | 7, 0.1899, 0.230 | 9, 0.0235, 0.068 | 6, 0.0698, 0.122 | 5, 0.0799, 0.146 | 8, 0.0745, 0.128 | 7, 0.1333, 0.216 | 0, 0.2137, 0.289 | 4, 0.3019, 0.385 |
| ratio | 18 | 8, 0.1176, 0.205 | 14, 0.0285, 0.078 | 11, 0.0549, 0.120 | 9, 0.1319, 0.203 | 14, 0.0517, 0.101 | 8, 0.1070, 0.240 | 0, 0.1733, 0.361 | 0, 0.2364, 0.455 |
| power | 12 | 6, 0.0707, 0.104 | 8, 0.0019, 0.023 | 3, 0.0103, 0.051 | 6, 0.0201, 0.096 | 9, 0.0054, 0.044 | 5, 0.0345, 0.125 | 2, 0.0430, 0.157 | 5, 0.1263, 0.246 |
| poly | 18 | 7, 0.0006, 0.018 | 13, 0.0005, 0.016 | 5, 0.0085, 0.032 | 2, 0.0226, 0.102 | 4, 0.0070, 0.035 | 2, 0.0379, 0.138 | 3, 0.0889, 0.206 | 5, 0.0868, 0.205 |
| quad | 24 | 4, 0.0931, 0.207 | 12, 0.0625, 0.130 | 2, 0.0889, 0.185 | 3, 0.1275, 0.279 | 5, 0.1033, 0.239 | 0, 0.3893, 0.560 | 3, 0.0453, 0.141 | 7, 0.1656, 0.305 |
| sparsequad | 6 | 3, 0.3074, 0.357 | 3, 0.3030, 0.345 | 4, 0.1822, 0.219 | 0, 0.2094, 0.310 | 1, 0.1918, 0.264 | 0, 0.3467, 0.484 | 0, 0.1108, 0.171 | 0, 0.2697, 0.347 |
| interaction | 18 | 16, 0.0050, 0.043 | 16, 0.0058, 0.048 | 6, 0.0073, 0.059 | 6, 0.0720, 0.200 | 8, 0.0454, 0.130 | 2, 0.3884, 0.529 | 0, 0.0117, 0.079 | 12, 0.0366, 0.100 |

- "Extra terms" and "median nodes" are not recorded for the packages (shown as 0).
- lasso2 and susier2 cannot represent ratios, cubes, products of 3 inputs or degree 3 and 4.
- Hosts differ; each package's budget is scaled by its own host factor. The graph model may also use the lognormal noise model; the packages minimise squared error.
- `units+factors` was the better of two variants on these same sets, a small selection effect in its favour.

## Not done
SISSO++ and TabPFN on this benchmark; a harm check of the search changes themselves against v2 (the harm check here compares only the group code on and off); nguyen; 600 s budgets; the MSE each search change contributes on its own.

## Harm check of the group code (written before the run)
Code: units + factor screen, deadline checked inside `climb`. Arms: `GROUP=1` against off, interleaved, 120 s x host factor. `core_harm.py`.
Suites: classic noise seed 0 (80 runs), linreg (60), sim_rand 4,100-4,159 (60), new_forms noise seed 0 (70); 270 runs per arm.
Mark set by the coordinating session: right equations down by at most 2 in total, MSE at most 3% higher.
MSE here = squared error on noise-free test points / that of median(y_train), capped at 1 per run, mean over all 270 runs; no answer or more than 138 s = 1 and not right.
Right = the suite's own criterion (domain rule for the noise family; linreg: exactly the true inputs and product; sim_rand: also no more roots than true terms).

Interruption during the run: `units` built triples for every p and ran out of memory on linreg with p >= 500, in both arms alike (no earlier test here had p > 50). Fixed: triples only for p <= 50, pairs above. The 160 classic rows (few inputs, code path unchanged) were kept; all linreg rows made so far were discarded (`results/core_harm_discarded.jsonl`) and rerun in both arms. Only the failure status of the rows was looked at before this decision, no comparison of the arms.

### Result: the group code FAILS the harm check
Right equations down by 7 net (202 to 195; mark: at most 2). MSE up 1.8% (mark: at most 3%), inside.

| suite | n | right: off, on | on only / off only | capped mean MSE: off, on, ratio | median MSE: off, on | failed or late: off, on |
|---|---|---|---|---|---|---|
| classic | 80 | 72, 70 | 1 / 3 | 0.0001, 0.0001, 1.337 | 1.2e-05, 1.1e-05 | 0, 0 |
| linreg | 60 | 50, 49 | 2 / 3 | 0.1067, 0.0950, 0.890 | 0.00022, 0.00022 | 0, 0 |
| rand | 60 | 23, 20 | 0 / 3 | 0.2293, 0.2472, 1.078 | 0.001, 0.0011 | 0, 0 |
| new_forms | 70 | 57, 56 | 0 / 1 | 0.0003, 0.0003, 0.965 | 1.2e-05, 1.2e-05 | 0, 0 |
| all | 270 | 202, 195 | 3 / 10 | 0.0748, 0.0761, 1.018 | 4.6e-05, 4.6e-05 | 0, 0 |

- **Two different bases.** The +13 right equations on the 108 polynomial / product sets (71 to 84) were measured on top of the ONE screen (2d6bb5e, not adopted); the -7 here on top of units + factor screen. The two numbers must not be added up, and the gain on top of units + factors was not measured.
- Decision of the coordinating session: the group code does not go in, and the owner is not asked to approve it.
- 13 sets change: 3 won, 10 lost (exact two-sided test p = .09).
- What is lost: a false extra term among linear or product terms (linreg 10, 18, 38; rand 4139), or a polynomial / a function plus a linear term in place of the true law (classic 135, 165, 171; new_forms 27; rand 4111, 4141).
- What is won: linreg with p > n and one product (53, 58), Haldane (classic 216).
- In linreg the wrong picks score 64 to 135 nats higher than the right ones under the group code (that is mostly the cheaper code of the many true terms, which the right equation would get as well).
- Redone in both arms with the fix 733ccc2, 2 fits at a time: rand 4114 (crash in both arms: more parameters than rows) and rand 4151 (group off killed by the memory of the fits next to it). Rows before the redo: `results/core_harm_before_redo.jsonl`.
- All four suites are development data.

## Does the shape price do the group code's work? (written before the run)
108 new sets, seeds 720,216-720,323, none looked at before. Four arms next to each other, 4 fits in parallel, 120 s x host factor, max_gb 3.5, the same runner (`core_poly.py`) in all.
- `units`: this branch, group code off
- `move`: the regression move, f258d6a unchanged
- `move+group`: f258d6a with the group code (`notes/core_group_on_f258d6a.patch`): the price and its fast versions only, one tree per monomial. The inner regressions of the move still propose with per-term prices, so the search is not adapted to the group code.
- `Bg`: one-framework 76d2703 unchanged. It also changes the prior of the coefficients (scale rule) and has a dense linear part, so a difference to another arm is not the shape price alone. Linear answers: joint MAP of (subset, dense), its author's rule.

Reported in this order: capped mean MSE, MAE, right equations, extra terms, length; per form; paired tests.
The question is answered by `Bg` against `move+group`. Comparing `move+group` with `move` gives what the group code adds to the move. The shape price "does the work" if `Bg` has at most 2 fewer right equations and at most 5% higher capped mean MSE in range than `move+group` (the margins of the swap rule; the coordinating session gave no numbers for this question).
Development sets used to test the port: 720,011, 720,019, 720,032.

### Change of step 2 at 13:05 UTC, 2026-12-22, before any comparison was read
The arms `move+group` and `Bg` are dropped: the group code failed its harm check, and Bg failed its own fresh test on another branch, so neither can go in whatever this test shows (decision of the coordinating session). No further fits of them are started. Their finished rows stay in the files and are not reported. The question about the shape price is therefore not answered here.
What remains: `move` (f258d6a) against `units` on all 108 sets; 720,216-720,275 on this host, 720,276-720,323 on another, both arms of a set on the same host. Mark: `move` has at most 2 fewer right equations and at most 5% higher capped mean MSE in range.
Until this change the sets ran with four arms next to each other, afterwards with two; always 4 fits in parallel.

### Result of step 2: the move (f258d6a) FAILS
Right equations 69 to 62 (-7; mark: at most -2). Capped mean MSE in range 0.80 times that of `units` (mark: at most 1.05), met. By host: -4 of 60 (host factor 1.30), -3 of 48 (1.54).
All 216 rows ok. Rows of the two halves: `results/core_s2_host{1,2}_*.jsonl`, joined: `results/core_s2_{unit,syn}.jsonl`.

108 data sets

| arm | MSE in: median, capped mean | MSE ex: median, capped mean | MAE in | MAE ex | exact | exact, visible | extra terms: runs, total | median nodes | no answer | s: median, max |
|---|---|---|---|---|---|---|---|---|---|---|
| units | 0.00037, 0.0896 | 0.0013, 0.1239 | 0.019, 0.1296 | 0.037, 0.1798 | 69/108 | 69/85 | 2, 16 | 5 | 2 | 18, 140 |
| move | 0.00052, 0.0718 | 0.0014, 0.1144 | 0.022, 0.1155 | 0.038, 0.1773 | 62/108 | 62/85 | 2, 16 | 6 | 0 | 84, 135 |

| b against a | capped mean MSE in, b / a | capped mean MSE ex, b / a | exact b - a | exact only b / only a (McNemar p) | MSE in lower / higher by > 5% (sign test p) |
|---|---|---|---|---|---|
| move against units | 0.80 [0.52, 1.16] | 0.92 [0.71, 1.20] | -7 [-12, -2] | 2 / 9 (p = 0.065) | 9 / 18 (p = 0.12) |

| form | n | units: exact, MSE in, MAE in (capped means) | move: exact, MSE in, MAE in (capped means) |
|---|---|---|---|
| product | 12 | 12, 0.0010, 0.023 | 11, 0.0841, 0.101 |
| ratio | 18 | 17, 0.0225, 0.054 | 15, 0.0228, 0.055 |
| power | 12 | 9, 0.0034, 0.028 | 8, 0.0035, 0.028 |
| poly | 18 | 6, 0.0619, 0.108 | 6, 0.0063, 0.052 |
| quad | 24 | 10, 0.1425, 0.207 | 7, 0.1458, 0.226 |
| sparsequad | 6 | 5, 0.0037, 0.037 | 5, 0.0024, 0.032 |
| interaction | 18 | 10, 0.2588, 0.293 | 10, 0.1482, 0.187 |

**A bug in f258d6a, found in these rows.** After the deadline `state()` returns a placeholder with prior 0, and `adopt()` stored the refitted state with that prior: such an equation competes on its evidence alone. The reported answer of 24 of the 108 move runs has prior 0 (25 with the answer under the generating noise); no `units` run has. Fixed on `synthesis` in 1f2ca96. The verdict above is for the program as run and stands.

## Fresh test of the fixed move (written before the run)
108 new sets, seeds 720,324-720,431, none looked at before. Two arms next to each other, 4 fits in parallel, 120 s x host factor, max_gb 3.5, runner `core_poly.py` of e2aff9e in both.
- `units`: e2aff9e, group code off (the arm of step 2, unchanged)
- `move`: the merged commit with the deadline fix; its hash is added here before the first fit
Mark, as in step 2: at most 2 fewer right equations and at most 5% higher capped mean MSE in range. One comparison, after all 216 rows are there. Reported in the same tables as step 2.
Split over two hosts, both arms of a set on the same host: 720,324-720,377 and 720,378-720,431.

### Fresh test on hold (14:27 UTC, 2026-12-22): no set of 720,324-720,431 has been run or looked at
The deadline bug is not the main reason of the loss: with only the prior in `adopt()` corrected and the 25 affected sets rerun, the move has 64 right equations against 69 of `units` (-5), capped mean MSE in range still 0.80 times (`results/core_s2_deadline_fix.jsonl`, joined `results/core_s2_syn_fixed.jsonl`). Decision of the coordinating session: first find what restores the loss, on the 108 sets already seen (720,216-720,323). Everything below on these sets is development.
- `P`: fbcde1e + the change of peel in e4542bd (`notes/core_P_on_fbcde1e.patch`): every pilot's answer is improved, scores on up to 1,000 rows
- `F`: fbcde1e + one more starting state from units + factors
  (`notes/core_F_on_fbcde1e.patch`, 18 lines added, 1 changed): `monostart`, the monomial screen. The sets lost are sums of squares and products, a cube and a ratio at p = 50, i.e. sparse regressions on monomials; no other part of units + factors is needed for them. Greedy on the exact score, triples for p <= 12, screened on up to 1,000 rows, at most half of the time left. The settings were chosen on about a dozen of these seen sets.
- `E`: P + a root that is never empty (`notes/core_E_on_fbcde1e.patch`, 3 lines changed), no `monostart`. For 720253, x6*x8*x10 on a symmetric box, no single term or pair pays: the root regression was empty, so no context was grown and the search stopped after 0.4 s. Now it starts from any one term.

Choice, fixed by the coordinating session at about 15:05 UTC before any result of E or F was read (P was known): E if it has at least as many right equations as `units` with an MSE not higher; F (or E + monostart) only if it has at least 3 more right equations than E. Then one fresh test of the chosen one on 720,324-720,431, marks as above.

Results on the 108 seen sets (development), before E was read. `move` is f258d6a with the deadline fix.

| arm | right | capped mean MSE in | ex | median s | extra terms |
|---|---|---|---|---|---|
| units | 69 | 0.0896 | 0.1239 | 18 | 16 |
| move | 64 | 0.0718 | 0.1215 | 84 | 15 |
| P | 67 | 0.0713 | 0.1145 | 96 | 0 |
| F | 68 | 0.0711 | 0.1167 | 72 | 38 |

F against P: +1 (5 / 4), although F was tuned on 14 of these sets. F wins the three quad5 and 720253, and loses 720225, 720267 (late), 720299 and 720302. Host factors 1.29 (first 60 sets) and 1.66 (last 48).

### Arm E and the choice
E: 69 right against 69 of `units` (4 / 4) and 67 of P (2 / 0); capped mean MSE in range 0.0621, 0.69 [0.45, 0.92] times `units`; ex 0.1062, 0.86 [0.63, 1.15]; median 109 s against 18 s; no extra terms. F is 1 below E. By the rule above E is chosen, and it meets the rule exactly, without a margin. These sets were used to find the fix, so this is no evidence yet. E still loses the three quad5 (720229, 720265, 720319), which `units` gets.
Host factors: E 0.99 (all 108 sets), the others as above; the comparison is between hosts with scaled budgets.

## Fresh test, final form (16:15 UTC, 2026-12-22, before the first fit on 720,324-720,431)
Seeds, runner, budget, tables and mark as registered above in 1ca431e. The `move` arm is `root` = search-additive 6aac3e1 + `notes/core_root_fix_on_6aac3e1.patch` (3 lines). 6aac3e1 contains the deadline fix and the change of P; against arm E it differs only in clock checks. `units` = e2aff9e. Checksums: `results/fresh_sha256.txt`.
Mark: at most 2 fewer right equations and at most 5% higher capped mean MSE in range. One comparison, after all 216 rows are there.
Three hosts, both arms of a set on the same host: 720,324-720,359, 720,360-720,395, 720,396-720,431 (instead of two).

### Result of the fresh test: FAIL
Right equations 69 to 65 (-4; mark: at most -2): missed. Capped mean MSE in range 0.85 times `units` (mark: at most 1.05): met. By host 24/23, 26/24, 19/18.
216 rows, all ok; `units` has one late run (720336, 141 s, counted as a failure). Rows: `results/core_fresh_{unit,root}.jsonl`.

108 data sets

| arm | MSE in: median, capped mean | MSE ex: median, capped mean | MAE in | MAE ex | exact | exact, visible | extra terms: runs, total | median nodes | no answer | s: median, max |
|---|---|---|---|---|---|---|---|---|---|---|
| units | 0.00026, 0.0678 | 0.0011, 0.0987 | 0.019, 0.1118 | 0.035, 0.1519 | 69/108 | 68/84 | 1, 1 | 6 | 1 | 24, 141 |
| move | 0.0003, 0.0576 | 0.0011, 0.0981 | 0.019, 0.1011 | 0.033, 0.1534 | 65/108 | 64/84 | 1, 1 | 6 | 0 | 120, 124 |

| b against a | capped mean MSE in, b / a | capped mean MSE ex, b / a | exact b - a | exact only b / only a (McNemar p) | MSE in lower / higher by > 5% (sign test p) |
|---|---|---|---|---|---|
| move against units | 0.85 [0.62, 0.99] | 0.99 [0.82, 1.18] | -4 [-9, 1] | 3 / 7 (p = 0.34) | 10 / 9 (p = 1) |

| form | n | units: exact, MSE in, MAE in (capped means) | move: exact, MSE in, MAE in (capped means) |
|---|---|---|---|
| product | 12 | 10, 0.0057, 0.038 | 10, 0.0057, 0.038 |
| ratio | 18 | 16, 0.0428, 0.075 | 16, 0.0428, 0.075 |
| power | 12 | 10, 0.0210, 0.060 | 10, 0.0210, 0.060 |
| poly | 18 | 10, 0.0546, 0.077 | 6, 0.0547, 0.078 |
| quad | 24 | 10, 0.1955, 0.249 | 9, 0.1523, 0.207 |
| sparsequad | 6 | 4, 0.0074, 0.056 | 3, 0.0074, 0.057 |
| interaction | 18 | 9, 0.0283, 0.102 | 11, 0.0247, 0.094 |

- The lower MSE is almost entirely that one late run: without 720336 the ratio is 0.98 (0.0591, 0.0581).
- 7 sets lost, 3 won. In 5 of the 7 the move's wrong equation scores 0.1 to 3.8 nats HIGHER than the truth (720332, 720338, 720369, 720387, 720405: a polynomial replaced by sin, cos, exp or 1/exp of the same input); 2 are search failures (720333, 720354). `units` got those 5 because its search did not reach the better scoring wrong equation, so more search does not restore them.
- Median time 120 s against 24 s: most runs of the move use the whole budget.
- The root fix acts only when no term pays, but `peel` is also called with the current equation frozen, and there "nothing more pays" is the normal case at a good equation. In 720019 the fallback ran in 22 of 31 such calls and in 0 of 16 calls with nothing frozen.

### The 5 lost sets where a wrong equation scores higher (after the fact, on seen sets)
The rows do not hold the list of scored equations, so these 5 searches were rerun with the tested program (same answer in all 5). `core_ties.py`, `results/core_fresh_near_ties.jsonl`. Distances are rms over the 2,000 noise-free test points, in units of the noise sd.

| seed | wrong instead of true part | N | score above the truth | distance of the two in range | error in range: wrong, true | error outside: wrong, true | truth in the search's list within 3 nats |
|---|---|---|---|---|---|---|---|
| 720332 | sin(x) for x^3 | 5000 | 1.0 | 0.006 | 0.025, 0.023 | 0.53, 0.32 | yes, rank 3 |
| 720338 | sin(x8) for x8^2 | 1000 | 0.1 | 0.041 | 0.138, 0.133 | 1.29, 0.20 | yes, rank 2 |
| 720369 | exp(x) + (c + x)^4 for x^2 + x^3 + x^4 | 1000 | 0.8 | 0.041 | 0.082, 0.069 | 10.6, 2.2 | yes, rank 2 |
| 720405 | cos(x) + exp(c x) for x^2 + x^3 + x^4 | 5000 | 1.1 | 0.023 | 0.052, 0.047 | 3.1, 0.9 | no: never scored |
| 720387 | exp(-x) for x + x^3 + x^4 | 200 | 3.8 | 0.46 | 0.51, 0.11 | 27, 1.0 | no: scored, rank 16 |

- A "runner-up within 3 nats" line shows the true equation in 3 of 5, provided it lists all near ties and not only the first (3 to 14 equations per set lie within 3 nats).
- In 4 of 5 the two equations are the same in range (at most 0.04 noise sd apart), so the data cannot separate them. Outside the range the wrong one is worse in all 5, by 1.6 to 26 times.
- 720387 is not a tie: the wrong equation fits clearly worse and wins by its shorter code (N = 200).
