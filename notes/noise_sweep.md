# Noise level x noise family sweep (branch stress)

Code: `sweep.py` (data, noise, methods; ~75 lines), `sweep_table.py` (tables). One result file per run in `results/sweep/*.json` (data, SNR, family, seed, method). Reproduce: `python sweep.py jobs 2 > jobs.txt; xargs -P4 -L1 python sweep.py run < jobs.txt; python sweep_table.py`.
graph-v2 is `origin/graph-v2` fbadc8b (copied unedited to `v2new/`, with `bench_odd.py` from 744103b), run through `bench_unified.fit` = the standing domain rule (integer y -> Poisson; y <= 0 -> Normal; else the better of Normal / LogNormal by log marginal likelihood).
Baselines: `baselines_fm.py` (spike-and-slab NUTS+DiscreteHMCGibbs, SuSiE port; PIP > .5), LassoCV(5), and for Poisson data sklearn `PoissonRegressor(alpha=1)` on all inputs. LogNormal data: ss / susie / lasso are fitted on log y (prediction exp(.)). Poisson data: ss / susie / lasso are fitted on y as if Normal.

## Status and cuts (read first)

- **Seeds: 2 (cut from the requested 3), complete for every cell except those listed below** (2362 of 2400 runs; all 38 missing runs are graph-v2). The x/n denominators in the tables are the runs present.
- **Not completed (graph-v2):** `p100` and `p100_int` LogNormal and Poisson cells (OOM-killed by the 15 GB limit or timed out; the Poisson `p100` SNR 2/5/10 seed-0 rows exist, 29 runs missing). A last retry of `p100` LogNormal SNR 10 seed 0 alone on the idle machine grew from 4.5 GB to 13.4 GB over 40 minutes and had not finished when I stopped it, so this is a memory / run-length problem of graph-v2 on N = 2000 LogNormal data, not just contention. These cells show `-`.
- **graph-v2 crashes (not ours): `TypeError: 'State' object is not iterable` at `graph_eml.py:373`** (`max(l[0].st, *path, ...)` in the p > 12 greedy-path initialisation, when `path` is a single State). Hit for `p500_n50` Poisson SNR 2 seed 0, `p500_n50_int` Poisson SNR 2 / 5 and LogNormal SNR 10 / 50 seed 0, and and seed-1 cells `p500_n50` Poisson SNR 2 / 5, `p500_n50_int` Poisson SNR 2 / 10 (9 runs in all). These show `-` / smaller n. Not fixed here (file owned by graph-v2).
- Poisson "SNR": the mean level m0 = {2: 1, 5: 4, 10: 12, 50: 40} with log-mean = log m0 + .5 * z-scored mean function, so counts are ~0 - 150. The SNR column is therefore a count-level knob, not comparable to the others.
- LogNormal: y = exp(f + eps), f = z-scored mean function, eps ~ N(0, 1/SNR^2).
- Heteroscedastic: sd_i proportional to (1 + |mu_i|) or |mu_i|, scaled so the average noise variance equals the homoscedastic one at the same SNR. t3: unit-variance Student-t(3).

## Definitions

- *exact* (linreg): selected leaf inputs = the 5 true inputs, no other roots; for `*_int` v2 must also hold exactly the true product root. Baselines cannot represent an interaction, so for `*_int` and odd data their *exact* is `n/a` (shown `n=` runs); read their fp, K and R2.
- *exact* (odd): v2's MAP structure, refit to the noiseless train box, equals the truth to 1e-6 (`bench_unified.check`). Baselines on odd truths: no exactness; K = number of selected inputs.
- fp = selected non-true inputs + non-leaf roots (v2). K = mean number of selected terms. R2 = **median** over runs vs the noiseless test mean function (LogNormal: the median exp(f)); odd truths: the extrapolation box (upper 30% of every range). Poisson also reports the median test deviance on a noisy draw.
- cov90 = fraction of selected true inputs whose 90% interval (v2 Laplace, only when the chosen family matches the generating one and the family is Normal or LogNormal) contains the true coefficient (scaled to the link). ss / susie / lasso / PoissonRegressor have no intervals.
- secs = mean per run on a loaded 4-core box with 4 workers; v2 time includes both families when y > 0.

## Findings

(See the tables; the numbers below are exact counts over the runs present.)

- **Linear regimes, Normal-like families (normal / het1 / het2 / t3), `p100`:** v2 is exact in all 32 runs (4 families x 4 SNR x 2 seeds), as are spike-and-slab (32/32) and SuSiE (all but 3). LassoCV is almost never exact (1/32) because of its false positives. So at N = 2000 the family does not matter, and nothing separates v2 from spike-and-slab except time (v2 2-6 s, ss 20-30 s).
- **`p500_n50` (N = 50), Normal-like families:** v2 and ss are exact in 6/8 and 5-7/8; both fail at SNR 2 (0/10 for v2) and are exact from SNR 5 up; SuSiE and Lasso are mostly not exact (fp 1.5-6, 15-40).
- **LogNormal data at `p500_n50`: v2 0/8 exact although the rule picks LogNormal every time.** It returns 1-2 of the 5 true inputs and no false positives in 3-12 s. This is a search failure: for seeds 0 and 1 at SNR 10 the true graph (5 leaf roots under the exp top) scores -38.2 / -35.1 against the found MAP at -74.4 / -68.7, a gap of ~36 nats (`/tmp` check, reproduced by `BU.fit` + `m.state(1, true leaves)`). Spike-and-slab on log y gets 6/8 exact. The older fa6b1a6 code recovered 5/5 on a similar LogNormal cell at `p500_n50` (stress.md, domain-rule section), so this looks like a regression of the fast path on LogNormal evidence (different noise level, not an identical comparison).
- **`p500_n50_int` (N = 50 with an interaction): v2 0/42 exact in every family**, the known "p > n with an interaction" search failure of graph-v2 (not fixed by the fast path).
- **Poisson, `p500_n50`:** v2 0/5, spike-and-slab 0/8, SuSiE 0/8 (they are fitted on y as if Normal): nobody recovers the support. Predictions are mixed: median deviance at SNR 10 / 50 is v2 5.2 / 4.1, lasso 3.7 / 7.9, SuSiE 4.7 / 11.0, ss 5.9 / 13.6; median R2 at SNR 10 / 50 is v2 .26 / .75, SuSiE .43 / .59, lasso .36 / .54. So v2 is best only at SNR 50. PoissonRegressor with all 500 inputs: R2 ~ 0.
- **Poisson, `p100`:** v2 picks Poisson in all completed runs, exact in 2 of 3 (the third has one false positive); the others have support exact (ss / susie) but R2 .88 and deviance 2.9-7.8 at SNR 10-50 against v2's R2 .99-1.00 and deviance ~1.0-1.1 (the Poisson likelihood is what separates them at high counts). The all-input PoissonRegressor reaches deviance ~1.0-1.1 (no selection). Time: v2 100-420 s per run (up to 4.5 GB).
- **Odd truths (p = 10, N = 1000, extrapolation):** v2 recovers the exact structure in 54/64 (normal), 49/64 (het1), 52/64 (het2), 52/64 (t3), 49/64 (LogNormal), 29/64 (Poisson) runs. By SNR: 52/96 at SNR 2, 72/96 at 5, 76/96 at 10, 85/96 at 50. By truth (all families, 48 runs each): x1/x2+x3 47, 3lin+2inter 46, x1^2*x2-x3 45, lin+1.5x1x2 44, lin+x1x2x3 38, x1x2/x3^2 25, exp(.5x1)+x2x3 24, ln(x1)*x2 16. The linear baselines extrapolate with R2 ~ -3.8 on Normal-like data (negative on LogNormal too, -0.5 to -2.7 depending on SNR), far worse than predicting the mean, because the truths are not linear: this shows what a linear method cannot do on these truths, not a defect on its home ground.
- **Domain rule on the Normal-like families:** the rule picks Normal in 100% of the linreg Normal / het / t3 runs (y <= 0 there, so it is trivially Normal). On the odd truths (y > 0) the rule picks LogNormal in 35 / 64 het1 and 38 / 64 het2 runs (multiplicative-looking noise), Normal in 61/64 t3 and 63/64 normal runs, LogNormal in 64/64 LogNormal runs, Poisson in 64/64 Poisson runs. So the rule does not switch to LogNormal on homoscedastic Normal data and does switch on heteroscedastic data with sd proportional to the mean.
- **Coverage:** 90% intervals in the cells where they exist: .67-1.0 over the cells with intervals (n = 10-25 intervals per cell, so se ~ .06-.1); no cell shows systematic collapse, but the heteroscedastic cells are too sparse in intervals to say more.
- **Cost:** v2 is the slowest method everywhere except SuSiE/Lasso (~1 s): 2-8 s at linreg Normal-like cells, 30-640 s on odd truths with y > 0, up to 30+ min (and 6-10 GB) for `p100` LogNormal and Poisson.

## The 9 crashed runs, rerun at graph-v2 7f6ec0d

Fix (one line, `graph_eml.py:373`: `max([l[0].st, *path], key=...)`); files in `v2new_7f6ec0d/`, rows in `results/sweep_7f6ec0d/` (field `v2dir`). Same seeds and data as the crashed runs; they are NOT in the tables below (which are fbadc8b). All 9 now run (1-13 s) but none recovers the structure: v2 selects 0-2 of the true inputs, no false positives, test R2 -0.17 to 0.45.

| data | SNR | family | seed | chosen | selected (tp) | exact | R2 | secs |
|---|---|---|---|---|---|---|---|---|
| p500_n50 | 2 | poisson | 0 | poisson | 0 | no | -0.017 | 1 |
| p500_n50 | 2 | poisson | 1 | poisson | 0 | no | -0.003 | 1 |
| p500_n50 | 5 | poisson | 1 | poisson | 1 | no | 0.322 | 2 |
| p500_n50_int | 2 | poisson | 0 | poisson | 0 | no | -0.014 | 1 |
| p500_n50_int | 2 | poisson | 1 | poisson | 0 | no | -0.035 | 1 |
| p500_n50_int | 5 | poisson | 0 | poisson | 1 | no | 0.163 | 2 |
| p500_n50_int | 10 | poisson | 1 | poisson | 2 | no | 0.450 | 13 |
| p500_n50_int | 10 | lognormal | 0 | lognormal | 0 | no | -0.150 | 2 |
| p500_n50_int | 50 | lognormal | 0 | lognormal | 0 | no | -0.169 | 2 |

The 29 `p100` / `p100_int` LogNormal / Poisson graph-v2 runs stay marked OOM / timeout.

## Tables


### p100

cell = exact/n (n/a: n = runs)  fp (or K = mean #selected terms)  median test R2  [median Poisson deviance]  cov90  mean secs  [families chosen by v2]

| family | snr | v2 | ss | susie | lasso | pois |
|---|---|---|---|---|---|---|
| normal | 2 | 2/2 fp0.0 R2 0.999 cov0.90 4s [normal] | 2/2 fp0.0 R2 0.999 30s | 2/2 fp0.0 R2 0.999 0s | 0/2 fp12.0 R2 0.998 1s | - |
| normal | 5 | 2/2 fp0.0 R2 1.000 cov0.80 5s [normal] | 2/2 fp0.0 R2 1.000 27s | 1/2 fp0.5 R2 1.000 0s | 0/2 fp7.5 R2 0.999 1s | - |
| normal | 10 | 2/2 fp0.0 R2 1.000 cov1.00 4s [normal] | 2/2 fp0.0 R2 1.000 24s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp12.0 R2 1.000 1s | - |
| normal | 50 | 2/2 fp0.0 R2 1.000 cov1.00 4s [normal] | 2/2 fp0.0 R2 1.000 28s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp20.0 R2 1.000 1s | - |
| het1 | 2 | 2/2 fp0.0 R2 0.999 5s [normal] | 2/2 fp0.0 R2 0.999 27s | 2/2 fp0.0 R2 0.999 0s | 0/2 fp4.5 R2 0.996 1s | - |
| het1 | 5 | 2/2 fp0.0 R2 1.000 4s [normal] | 2/2 fp0.0 R2 1.000 25s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp13.0 R2 1.000 1s | - |
| het1 | 10 | 2/2 fp0.0 R2 1.000 3s [normal] | 2/2 fp0.0 R2 1.000 24s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp5.0 R2 1.000 1s | - |
| het1 | 50 | 2/2 fp0.0 R2 1.000 4s [normal] | 2/2 fp0.0 R2 1.000 27s | 1/2 fp0.5 R2 1.000 0s | 0/2 fp25.0 R2 1.000 1s | - |
| het2 | 2 | 2/2 fp0.0 R2 1.000 4s [normal] | 2/2 fp0.0 R2 1.000 28s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp18.5 R2 0.998 1s | - |
| het2 | 5 | 2/2 fp0.0 R2 1.000 4s [normal] | 2/2 fp0.0 R2 1.000 26s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp23.0 R2 0.999 1s | - |
| het2 | 10 | 2/2 fp0.0 R2 1.000 3s [normal] | 2/2 fp0.0 R2 1.000 26s | 1/2 fp0.5 R2 1.000 0s | 0/2 fp12.0 R2 1.000 1s | - |
| het2 | 50 | 2/2 fp0.0 R2 1.000 4s [normal] | 2/2 fp0.0 R2 1.000 28s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp19.5 R2 1.000 1s | - |
| t3 | 2 | 2/2 fp0.0 R2 0.999 6s [normal] | 2/2 fp0.0 R2 0.999 29s | 2/2 fp0.0 R2 0.999 0s | 0/2 fp16.0 R2 0.998 1s | - |
| t3 | 5 | 2/2 fp0.0 R2 1.000 4s [normal] | 2/2 fp0.0 R2 1.000 26s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp13.5 R2 0.999 1s | - |
| t3 | 10 | 2/2 fp0.0 R2 1.000 4s [normal] | 2/2 fp0.0 R2 1.000 26s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp18.0 R2 1.000 1s | - |
| t3 | 50 | 2/2 fp0.0 R2 1.000 4s [normal] | 2/2 fp0.0 R2 1.000 28s | 2/2 fp0.0 R2 1.000 0s | 1/2 fp8.5 R2 1.000 1s | - |
| lognormal | 2 | - | 2/2 fp0.0 R2 0.999 29s | 2/2 fp0.0 R2 0.999 0s | 0/2 fp10.0 R2 0.992 1s | - |
| lognormal | 5 | - | 2/2 fp0.0 R2 1.000 26s | 1/2 fp0.5 R2 1.000 0s | 0/2 fp11.5 R2 0.997 1s | - |
| lognormal | 10 | - | 2/2 fp0.0 R2 1.000 26s | 2/2 fp0.0 R2 1.000 0s | 0/2 fp8.0 R2 1.000 1s | - |
| lognormal | 50 | - | 2/2 fp0.0 R2 1.000 36s | 2/2 fp0.0 R2 1.000 0s | 2/2 fp0.0 R2 1.000 1s | - |
| poisson | 2 | 1/1 fp0.0 R2 0.993 dev 1.1 102s [poisson] | 2/2 fp0.0 R2 0.871 dev 1.2 28s | 1/2 fp0.5 R2 0.866 dev 1.2 0s | 0/2 fp19.0 R2 0.833 dev 1.2 1s | n=2 K100.0 R2 0.665 dev 1.2 1s |
| poisson | 5 | 1/1 fp0.0 R2 0.995 dev 1.1 150s [poisson] | 2/2 fp0.0 R2 0.879 dev 1.6 25s | 2/2 fp0.0 R2 0.879 dev 1.6 0s | 0/2 fp6.5 R2 0.872 dev 1.4 1s | n=2 K100.0 R2 0.919 dev 1.1 1s |
| poisson | 10 | 0/1 fp1.0 R2 0.996 dev 1.0 420s [poisson] | 2/2 fp0.0 R2 0.879 dev 2.9 26s | 2/2 fp0.0 R2 0.879 dev 2.9 0s | 0/2 fp16.0 R2 0.879 dev 2.7 1s | n=2 K100.0 R2 0.978 dev 1.1 1s |
| poisson | 50 | - | 2/2 fp0.0 R2 0.880 dev 7.5 28s | 2/2 fp0.0 R2 0.879 dev 7.8 0s | 0/2 fp10.5 R2 0.880 dev 7.1 1s | n=2 K100.0 R2 0.994 dev 1.0 1s |

### odd (8 truths)

cell = exact/n (n/a: n = runs)  fp (or K = mean #selected terms)  median test R2  [median Poisson deviance]  cov90  mean secs  [families chosen by v2]

| family | snr | v2 | ss | susie | lasso | pois |
|---|---|---|---|---|---|---|
| normal | 2 | 10/16 K3.4 R2 0.972 38s [normal] | n=16 K4.0 R2 -3.793 15s | n=16 K7.6 R2 -3.475 0s | n=16 K7.5 R2 -3.434 1s | - |
| normal | 5 | 14/16 K2.8 R2 0.998 59s [normal] | n=16 K4.0 R2 -3.278 14s | n=16 K7.2 R2 -3.222 0s | n=16 K6.7 R2 -3.414 1s | - |
| normal | 10 | 15/16 K2.9 R2 1.000 60s [normal] | n=16 K4.1 R2 -3.465 14s | n=16 K7.5 R2 -3.394 0s | n=16 K6.6 R2 -3.612 1s | - |
| normal | 50 | 15/16 K2.9 R2 1.000 140s [normal,lognormal] | n=16 K4.1 R2 -3.433 15s | n=16 K7.3 R2 -3.364 0s | n=16 K6.5 R2 -3.518 1s | - |
| het1 | 2 | 10/16 K3.2 R2 0.937 37s [lognormal,normal] | n=16 K4.0 R2 -3.604 14s | n=16 K7.3 R2 -3.727 0s | n=16 K6.2 R2 -3.899 1s | - |
| het1 | 5 | 12/16 K3.2 R2 0.998 57s [lognormal,normal] | n=16 K4.0 R2 -3.372 14s | n=16 K7.4 R2 -3.344 0s | n=16 K7.1 R2 -3.372 1s | - |
| het1 | 10 | 13/16 K3.2 R2 0.999 142s [normal,lognormal] | n=16 K4.1 R2 -3.344 15s | n=16 K7.2 R2 -3.272 0s | n=16 K6.9 R2 -3.450 1s | - |
| het1 | 50 | 14/16 K3.0 R2 1.000 129s [normal,lognormal] | n=16 K4.1 R2 -3.435 15s | n=16 K7.5 R2 -3.314 0s | n=16 K6.6 R2 -3.519 1s | - |
| het2 | 2 | 9/16 K3.9 R2 0.973 34s [lognormal,normal] | n=16 K4.1 R2 -3.225 15s | n=16 K7.2 R2 -3.305 0s | n=16 K7.1 R2 -3.776 1s | - |
| het2 | 5 | 14/16 K3.0 R2 0.998 52s [lognormal,normal] | n=16 K4.0 R2 -3.544 14s | n=16 K7.6 R2 -3.576 0s | n=16 K6.5 R2 -3.912 1s | - |
| het2 | 10 | 14/16 K2.9 R2 1.000 124s [lognormal,normal] | n=16 K4.1 R2 -3.292 15s | n=16 K7.4 R2 -3.206 0s | n=16 K7.0 R2 -3.522 1s | - |
| het2 | 50 | 15/16 K2.9 R2 1.000 104s [lognormal,normal] | n=16 K4.1 R2 -3.411 15s | n=16 K7.1 R2 -3.312 0s | n=16 K6.6 R2 -3.538 1s | - |
| t3 | 2 | 11/16 K3.2 R2 0.969 23s [normal] | n=16 K4.1 R2 -3.556 14s | n=16 K7.2 R2 -3.413 0s | n=16 K7.7 R2 -3.687 1s | - |
| t3 | 5 | 13/16 K2.9 R2 0.997 55s [normal] | n=16 K4.1 R2 -3.533 14s | n=16 K7.1 R2 -3.347 0s | n=16 K6.7 R2 -3.379 1s | - |
| t3 | 10 | 13/16 K3.0 R2 1.000 60s [normal,lognormal] | n=16 K4.0 R2 -3.390 15s | n=16 K7.1 R2 -3.307 0s | n=16 K6.4 R2 -3.641 1s | - |
| t3 | 50 | 15/16 K2.9 R2 1.000 159s [normal,lognormal] | n=16 K4.1 R2 -3.414 15s | n=16 K7.3 R2 -3.317 0s | n=16 K6.8 R2 -3.532 1s | - |
| lognormal | 2 | 10/16 K3.3 R2 0.958 376s [lognormal] | n=16 K4.0 R2 -0.503 14s | n=16 K7.4 R2 -0.459 0s | n=16 K7.0 R2 -0.526 1s | - |
| lognormal | 5 | 11/16 K3.1 R2 0.997 556s [lognormal] | n=16 K4.1 R2 -0.526 14s | n=16 K6.9 R2 -0.519 0s | n=16 K7.4 R2 -0.532 1s | - |
| lognormal | 10 | 13/16 K2.9 R2 0.999 719s [lognormal] | n=16 K4.0 R2 -0.536 16s | n=16 K7.4 R2 -0.542 0s | n=16 K7.0 R2 -0.549 1s | - |
| lognormal | 50 | 15/16 K3.0 R2 1.000 442s [lognormal] | n=16 K4.0 R2 -0.537 15s | n=16 K7.2 R2 -0.536 0s | n=16 K6.6 R2 -0.541 1s | - |
| poisson | 2 | 2/16 K2.5 R2 -0.366 dev 2.7 19s [poisson] | n=16 K3.9 R2 -2.914 dev 13.1 14s | n=16 K7.8 R2 -2.931 dev 13.4 0s | n=16 K6.9 R2 -2.998 dev 14.5 1s | n=16 K10.0 R2 -4.845 dev 25.0 1s |
| poisson | 5 | 8/16 K3.1 R2 0.898 dev 1.3 28s [poisson] | n=16 K4.1 R2 -2.894 dev 54.0 14s | n=16 K7.4 R2 -2.896 dev 52.9 0s | n=16 K6.6 R2 -2.931 dev 53.1 1s | n=16 K10.0 R2 -3.263 dev 51.5 1s |
| poisson | 10 | 8/16 K3.6 R2 0.951 dev 1.3 40s [poisson] | n=16 K4.9 R2 -2.908 dev 162.4 15s | n=16 K7.5 R2 -2.881 dev 158.6 0s | n=16 K7.4 R2 -2.895 dev 160.3 1s | n=16 K10.0 R2 -2.054 dev 81.5 1s |
| poisson | 50 | 11/16 K3.1 R2 0.988 dev 1.4 79s [poisson] | n=16 K7.7 R2 -3.028 dev 561.7 14s | n=16 K7.0 R2 -2.907 dev 509.7 0s | n=16 K7.4 R2 -2.914 dev 511.1 1s | n=16 K10.0 R2 -1.356 dev 138.3 1s |

### p500_n50

cell = exact/n (n/a: n = runs)  fp (or K = mean #selected terms)  median test R2  [median Poisson deviance]  cov90  mean secs  [families chosen by v2]

| family | snr | v2 | ss | susie | lasso | pois |
|---|---|---|---|---|---|---|
| normal | 2 | 0/2 fp0.0 R2 0.475 cov0.75 7s [normal] | 1/2 fp0.0 R2 0.880 19s | 0/2 fp3.5 R2 0.683 0s | 0/2 fp31.5 R2 0.704 1s | - |
| normal | 5 | 2/2 fp0.0 R2 0.992 cov0.90 2s [normal] | 2/2 fp0.0 R2 0.991 20s | 1/2 fp1.5 R2 0.990 0s | 0/2 fp30.0 R2 0.941 1s | - |
| normal | 10 | 2/2 fp0.0 R2 0.998 cov0.90 2s [normal] | 2/2 fp0.0 R2 0.998 21s | 0/2 fp1.5 R2 0.998 0s | 0/2 fp16.5 R2 0.984 1s | - |
| normal | 50 | 2/2 fp0.0 R2 1.000 cov0.90 2s [normal] | 2/2 fp0.0 R2 1.000 23s | 0/2 fp3.0 R2 1.000 0s | 0/2 fp40.0 R2 0.999 1s | - |
| het1 | 2 | 0/2 fp0.0 R2 0.248 13s [normal] | 0/2 fp0.0 R2 0.621 21s | 0/2 fp5.0 R2 0.684 0s | 0/2 fp15.0 R2 0.670 1s | - |
| het1 | 5 | 2/2 fp0.0 R2 0.997 2s [normal] | 2/2 fp0.0 R2 0.996 19s | 0/2 fp2.5 R2 0.995 0s | 0/2 fp27.5 R2 0.926 1s | - |
| het1 | 10 | 2/2 fp0.0 R2 0.998 2s [normal] | 1/2 fp1.0 R2 0.996 20s | 0/2 fp5.0 R2 0.998 0s | 0/2 fp43.5 R2 0.984 1s | - |
| het1 | 50 | 2/2 fp0.0 R2 1.000 2s [normal] | 2/2 fp0.0 R2 1.000 22s | 0/2 fp4.0 R2 1.000 0s | 0/2 fp42.5 R2 0.999 1s | - |
| het2 | 2 | 0/2 fp0.0 R2 -0.032 5s [normal] | 0/2 fp2.0 R2 0.584 20s | 0/2 fp7.0 R2 0.604 1s | 0/2 fp24.0 R2 0.627 1s | - |
| het2 | 5 | 2/2 fp0.0 R2 0.988 3s [normal] | 2/2 fp0.0 R2 0.988 20s | 0/2 fp3.0 R2 0.987 0s | 0/2 fp27.0 R2 0.942 1s | - |
| het2 | 10 | 2/2 fp0.0 R2 0.999 2s [normal] | 1/2 fp0.5 R2 0.993 20s | 0/2 fp3.5 R2 0.997 1s | 0/2 fp38.0 R2 0.969 1s | - |
| het2 | 50 | 2/2 fp0.0 R2 1.000 2s [normal] | 2/2 fp0.0 R2 1.000 23s | 0/2 fp2.5 R2 1.000 0s | 0/2 fp37.0 R2 0.999 1s | - |
| t3 | 2 | 0/2 fp0.0 R2 0.578 13s [normal] | 1/2 fp0.0 R2 0.974 21s | 0/2 fp2.0 R2 0.779 1s | 0/2 fp32.5 R2 0.806 1s | - |
| t3 | 5 | 2/2 fp0.0 R2 0.996 2s [normal] | 2/2 fp0.0 R2 0.995 19s | 0/2 fp3.5 R2 0.993 0s | 0/2 fp18.0 R2 0.952 1s | - |
| t3 | 10 | 2/2 fp0.0 R2 0.999 2s [normal] | 2/2 fp0.0 R2 0.999 21s | 0/2 fp3.0 R2 0.998 0s | 0/2 fp36.5 R2 0.990 1s | - |
| t3 | 50 | 2/2 fp0.0 R2 1.000 2s [normal] | 2/2 fp0.0 R2 1.000 21s | 0/2 fp3.0 R2 1.000 0s | 0/2 fp32.0 R2 0.999 1s | - |
| lognormal | 2 | 0/2 fp0.0 R2 0.144 cov1.00 6s [lognormal] | 0/2 fp0.0 R2 0.297 19s | 0/2 fp3.0 R2 0.528 0s | 0/2 fp29.5 R2 0.372 1s | - |
| lognormal | 5 | 0/2 fp0.0 R2 0.264 cov0.67 5s [lognormal] | 2/2 fp0.0 R2 0.994 21s | 0/2 fp2.5 R2 0.990 0s | 0/2 fp36.0 R2 0.808 1s | - |
| lognormal | 10 | 0/2 fp0.0 R2 0.262 cov1.00 8s [lognormal] | 2/2 fp0.0 R2 0.996 21s | 1/2 fp3.5 R2 0.996 0s | 0/2 fp33.5 R2 0.946 1s | - |
| lognormal | 50 | 0/2 fp0.0 R2 0.255 cov1.00 7s [lognormal] | 2/2 fp0.0 R2 1.000 21s | 1/2 fp1.0 R2 1.000 0s | 0/2 fp34.5 R2 0.997 1s | - |
| poisson | 2 | - | 0/2 fp0.0 R2 -0.010 dev 1.4 19s | 0/2 fp5.5 R2 -0.683 dev 2.2 0s | 0/2 fp16.5 R2 -0.295 dev 1.8 1s | n=2 K500.0 R2 -0.450 dev 1.7 1s |
| poisson | 5 | 0/1 fp0.0 R2 0.131 dev 2.1 5s [poisson] | 0/2 fp0.0 R2 0.342 dev 2.1 19s | 0/2 fp3.0 R2 0.431 dev 1.9 0s | 0/2 fp21.0 R2 0.311 dev 2.0 1s | n=2 K500.0 R2 -0.212 dev 2.8 1s |
| poisson | 10 | 0/2 fp1.0 R2 0.260 dev 5.2 6s [poisson] | 0/2 fp2.0 R2 0.310 dev 5.9 21s | 0/2 fp4.0 R2 0.428 dev 4.7 1s | 0/2 fp18.0 R2 0.359 dev 3.7 1s | n=2 K500.0 R2 -0.054 dev 5.0 1s |
| poisson | 50 | 0/2 fp1.5 R2 0.745 dev 4.1 7s [poisson] | 0/2 fp0.0 R2 -0.006 dev 13.6 21s | 0/2 fp6.0 R2 0.593 dev 11.0 1s | 0/2 fp29.0 R2 0.538 dev 7.9 1s | n=2 K500.0 R2 0.018 dev 13.3 1s |

### p100_int

cell = exact/n (n/a: n = runs)  fp (or K = mean #selected terms)  median test R2  [median Poisson deviance]  cov90  mean secs  [families chosen by v2]

| family | snr | v2 | ss | susie | lasso | pois |
|---|---|---|---|---|---|---|
| normal | 2 | 2/2 fp0.0 R2 0.999 cov0.90 5s [normal] | n=2 fp0.0 R2 0.818 29s | n=2 fp0.0 R2 0.818 0s | n=2 fp10.5 R2 0.815 1s | - |
| normal | 5 | 2/2 fp0.0 R2 1.000 cov0.80 3s [normal] | n=2 fp0.0 R2 0.818 21s | n=2 fp0.0 R2 0.818 0s | n=2 fp10.5 R2 0.815 1s | - |
| normal | 10 | 2/2 fp0.0 R2 1.000 cov1.00 3s [normal] | n=2 fp0.0 R2 0.818 20s | n=2 fp0.0 R2 0.818 0s | n=2 fp6.5 R2 0.815 1s | - |
| normal | 50 | 2/2 fp0.0 R2 1.000 cov1.00 4s [normal] | n=2 fp0.0 R2 0.818 22s | n=2 fp0.0 R2 0.818 0s | n=2 fp6.0 R2 0.816 1s | - |
| het1 | 2 | 1/2 fp0.5 R2 0.998 5s [normal] | n=2 fp0.0 R2 0.818 29s | n=2 fp0.0 R2 0.818 0s | n=2 fp8.5 R2 0.813 1s | - |
| het1 | 5 | 2/2 fp0.0 R2 1.000 3s [normal] | n=2 fp0.0 R2 0.818 19s | n=2 fp0.0 R2 0.818 0s | n=2 fp13.0 R2 0.815 1s | - |
| het1 | 10 | 2/2 fp0.0 R2 1.000 3s [normal] | n=2 fp0.0 R2 0.818 20s | n=2 fp0.0 R2 0.818 0s | n=2 fp5.0 R2 0.816 1s | - |
| het1 | 50 | 2/2 fp0.0 R2 1.000 3s [normal] | n=2 fp0.0 R2 0.818 23s | n=2 fp0.0 R2 0.818 0s | n=2 fp6.0 R2 0.816 1s | - |
| het2 | 2 | 2/2 fp0.0 R2 0.999 4s [normal] | n=2 fp0.0 R2 0.818 30s | n=2 fp0.0 R2 0.818 0s | n=2 fp11.0 R2 0.813 1s | - |
| het2 | 5 | 2/2 fp0.0 R2 1.000 3s [normal] | n=2 fp0.0 R2 0.818 21s | n=2 fp0.0 R2 0.818 0s | n=2 fp9.5 R2 0.815 1s | - |
| het2 | 10 | 2/2 fp0.0 R2 1.000 3s [normal] | n=2 fp0.0 R2 0.818 22s | n=2 fp0.0 R2 0.818 0s | n=2 fp11.0 R2 0.816 1s | - |
| het2 | 50 | 2/2 fp0.0 R2 1.000 4s [normal] | n=2 fp0.0 R2 0.818 22s | n=2 fp0.0 R2 0.818 0s | n=2 fp6.5 R2 0.816 1s | - |
| t3 | 2 | 2/2 fp0.0 R2 0.999 5s [normal] | n=2 fp0.0 R2 0.818 28s | n=2 fp0.0 R2 0.818 0s | n=2 fp14.0 R2 0.814 2s | - |
| t3 | 5 | 2/2 fp0.0 R2 1.000 3s [normal] | n=2 fp0.0 R2 0.818 21s | n=2 fp0.0 R2 0.818 0s | n=2 fp7.0 R2 0.815 1s | - |
| t3 | 10 | 2/2 fp0.0 R2 1.000 4s [normal] | n=2 fp0.0 R2 0.819 24s | n=2 fp0.0 R2 0.819 0s | n=2 fp9.0 R2 0.816 1s | - |
| t3 | 50 | 2/2 fp0.0 R2 1.000 3s [normal] | n=2 fp0.0 R2 0.818 24s | n=2 fp0.0 R2 0.818 0s | n=2 fp5.5 R2 0.816 1s | - |
| lognormal | 2 | - | n=2 fp0.0 R2 0.328 23s | n=2 fp0.0 R2 0.329 0s | n=2 fp7.0 R2 0.365 1s | - |
| lognormal | 5 | - | n=2 fp0.0 R2 0.338 22s | n=2 fp0.0 R2 0.338 0s | n=2 fp9.5 R2 0.363 1s | - |
| lognormal | 10 | - | n=2 fp0.0 R2 0.330 23s | n=2 fp0.0 R2 0.330 0s | n=2 fp7.0 R2 0.354 1s | - |
| lognormal | 50 | - | n=2 fp0.0 R2 0.333 23s | n=2 fp0.0 R2 0.333 0s | n=2 fp6.5 R2 0.357 1s | - |
| poisson | 2 | - | n=2 fp0.0 R2 0.665 dev 1.2 22s | n=2 fp0.0 R2 0.665 dev 1.2 0s | n=2 fp23.5 R2 0.625 dev 1.2 1s | n=2 K100.0 R2 0.483 dev 1.2 1s |
| poisson | 5 | - | n=2 fp0.5 R2 0.679 dev 1.5 21s | n=2 fp0.5 R2 0.680 dev 1.5 0s | n=2 fp14.5 R2 0.676 dev 1.4 1s | n=2 K100.0 R2 0.641 dev 1.4 1s |
| poisson | 10 | - | n=2 fp0.0 R2 0.683 dev 2.4 21s | n=2 fp0.0 R2 0.683 dev 2.5 0s | n=2 fp8.0 R2 0.681 dev 2.2 1s | n=2 K100.0 R2 0.670 dev 1.8 1s |
| poisson | 50 | - | n=2 fp0.0 R2 0.686 dev 5.3 23s | n=2 fp0.0 R2 0.685 dev 5.7 0s | n=2 fp8.0 R2 0.682 dev 4.9 1s | n=2 K100.0 R2 0.675 dev 3.4 1s |

### p500_n50_int

cell = exact/n (n/a: n = runs)  fp (or K = mean #selected terms)  median test R2  [median Poisson deviance]  cov90  mean secs  [families chosen by v2]

| family | snr | v2 | ss | susie | lasso | pois |
|---|---|---|---|---|---|---|
| normal | 2 | 0/2 fp0.0 R2 0.146 cov1.00 2s [normal] | n=2 fp0.0 R2 0.238 20s | n=2 fp3.5 R2 0.278 0s | n=2 fp6.5 R2 0.388 1s | - |
| normal | 5 | 0/2 fp0.0 R2 0.131 cov1.00 2s [normal] | n=2 fp0.0 R2 0.576 19s | n=2 fp2.0 R2 0.618 0s | n=2 fp5.5 R2 0.412 1s | - |
| normal | 10 | 0/2 fp0.0 R2 -0.013 1s [normal] | n=2 fp0.0 R2 0.781 18s | n=2 fp1.0 R2 0.672 0s | n=2 fp14.0 R2 0.590 1s | - |
| normal | 50 | 0/2 fp0.0 R2 0.137 cov1.00 1s [normal] | n=2 fp0.0 R2 0.781 16s | n=2 fp1.5 R2 0.678 0s | n=2 fp25.5 R2 0.645 1s | - |
| het1 | 2 | 0/2 fp0.0 R2 0.104 2s [normal] | n=2 fp0.0 R2 0.241 21s | n=2 fp3.0 R2 0.331 0s | n=2 fp17.5 R2 0.383 1s | - |
| het1 | 5 | 0/2 fp0.0 R2 0.134 2s [normal] | n=2 fp0.0 R2 0.672 19s | n=2 fp1.5 R2 0.660 0s | n=2 fp10.0 R2 0.548 1s | - |
| het1 | 10 | 0/2 fp0.0 R2 0.134 2s [normal] | n=2 fp0.0 R2 0.778 18s | n=2 fp2.0 R2 0.674 1s | n=2 fp23.5 R2 0.641 1s | - |
| het1 | 50 | 0/2 fp0.0 R2 0.136 1s [normal] | n=2 fp2.5 R2 0.700 17s | n=2 fp2.0 R2 0.676 0s | n=2 fp9.0 R2 0.553 1s | - |
| het2 | 2 | 0/2 fp0.0 R2 0.065 3s [normal] | n=2 fp0.0 R2 0.636 21s | n=2 fp1.5 R2 0.551 0s | n=2 fp8.5 R2 0.353 1s | - |
| het2 | 5 | 0/2 fp0.0 R2 -0.012 3s [normal] | n=2 fp0.0 R2 0.720 19s | n=2 fp2.0 R2 0.699 1s | n=2 fp15.0 R2 0.598 1s | - |
| het2 | 10 | 0/2 fp0.0 R2 0.137 2s [normal] | n=2 fp0.0 R2 0.774 17s | n=2 fp3.0 R2 0.709 0s | n=2 fp19.5 R2 0.612 1s | - |
| het2 | 50 | 0/2 fp0.0 R2 0.138 1s [normal] | n=2 fp0.0 R2 0.781 17s | n=2 fp1.5 R2 0.676 0s | n=2 fp22.5 R2 0.619 1s | - |
| t3 | 2 | 0/2 fp0.0 R2 -0.007 1s [normal] | n=2 fp0.5 R2 0.158 20s | n=2 fp3.0 R2 0.269 0s | n=2 fp18.0 R2 0.429 1s | - |
| t3 | 5 | 0/2 fp0.0 R2 0.223 2s [normal] | n=2 fp0.0 R2 0.781 20s | n=2 fp2.0 R2 0.680 0s | n=2 fp25.0 R2 0.551 1s | - |
| t3 | 10 | 0/2 fp0.0 R2 0.139 2s [normal] | n=2 fp0.0 R2 0.780 18s | n=2 fp1.0 R2 0.681 0s | n=2 fp6.5 R2 0.533 1s | - |
| t3 | 50 | 0/2 fp0.0 R2 0.137 1s [normal] | n=2 fp0.0 R2 0.783 18s | n=2 fp1.5 R2 0.678 0s | n=2 fp23.5 R2 0.628 1s | - |
| lognormal | 2 | 0/2 fp0.0 R2 -0.110 5s [lognormal] | n=2 fp0.0 R2 -0.118 18s | n=2 fp3.0 R2 0.230 0s | n=2 fp19.0 R2 0.118 1s | - |
| lognormal | 5 | 0/2 fp0.0 R2 -0.028 cov1.00 3s [lognormal] | n=2 fp0.0 R2 0.343 19s | n=2 fp3.5 R2 0.323 0s | n=2 fp5.0 R2 0.147 1s | - |
| lognormal | 10 | 0/1 fp0.0 R2 -0.081 6s [lognormal] | n=2 fp0.0 R2 -0.107 17s | n=2 fp2.0 R2 0.318 0s | n=2 fp6.5 R2 0.157 1s | - |
| lognormal | 50 | 0/1 fp0.0 R2 0.099 cov1.00 6s [lognormal] | n=2 fp0.0 R2 0.369 17s | n=2 fp1.5 R2 0.341 0s | n=2 fp19.5 R2 0.296 1s | - |
| poisson | 2 | - | n=2 fp0.0 R2 -0.025 dev 1.4 19s | n=2 fp3.0 R2 -0.141 dev 1.4 0s | n=2 fp0.0 R2 -0.025 dev 1.4 1s | n=2 K500.0 R2 -0.568 dev 1.7 1s |
| poisson | 5 | 0/1 fp0.0 R2 0.223 dev 2.0 3s [poisson] | n=2 fp0.0 R2 0.079 dev 2.1 17s | n=2 fp1.5 R2 0.307 dev 1.9 0s | n=2 fp15.0 R2 0.318 dev 1.8 1s | n=2 K500.0 R2 -0.126 dev 2.4 1s |
| poisson | 10 | 0/1 fp0.0 R2 0.097 dev 3.4 13s [poisson] | n=2 fp0.0 R2 0.293 dev 3.7 17s | n=2 fp1.5 R2 0.239 dev 5.0 0s | n=2 fp1.0 R2 0.341 dev 3.2 1s | n=2 K500.0 R2 -0.020 dev 4.5 1s |
| poisson | 50 | 0/2 fp3.5 R2 0.051 dev 25.8 7s [poisson] | n=2 fp0.0 R2 -0.007 dev 12.2 17s | n=2 fp2.0 R2 0.375 dev 8.8 0s | n=2 fp3.5 R2 0.335 dev 8.1 1s | n=2 K500.0 R2 -0.015 dev 12.5 1s |

### odd truths, v2 exact by truth (all families and SNRs pooled; runs in brackets)

| truth | exact | runs |
|---|---|---|
| 3lin+2inter | 46 | 48 |
| exp(.5x1)+x2x3 | 24 | 48 |
| lin+1.5x1x2 | 44 | 48 |
| lin+x1x2x3 | 38 | 48 |
| ln(x1)*x2 | 16 | 48 |
| x1/x2+x3 | 47 | 48 |
| x1^2*x2-x3 | 45 | 48 |
| x1x2/x3^2 | 25 | 48 |
