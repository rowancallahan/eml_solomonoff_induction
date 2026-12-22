# Randomized-truth dev loop (branch rand-bench, v2 code fbadc8b)

`bench_rand.py` (85 lines) draws a fresh truth for each dev seed (0..1e5). The frozen holdout is never read. The only access is an assert that the manifest sha256 starts with f88a9b1d and that its names, truths and seeds don't overlap the draws (dev-range seed overlap: 0).
- **Function family.** sparse_lin, lin_odd (intercept + 0–5 linear + 1–2 odd terms), law (a jittered classic law + 0/2/7 distractor inputs), mult_log (c ∏ x^a), rational (Hill + 0–2 linear), periodic (sin(w x) + 0–2 linear). rand_classic = law with no distractors.
- **Noise family.** normal, hetero1 (sd ∝ 1+|f|), hetero|f| (sd ∝ |f|), t3, lognormal, poisson, nb2, nb10, gamma5. v2 fits normal / lognormal / poisson; t3 / NB / Gamma are fitted as normal / poisson / normal (misspecified).
- **Other draws.** SNR ∈ {2, 5, 10, 50} (sd(f)/sd(noise); Poisson/NB: f rescaled so that sd(f)/sqrt(mean f) = SNR; Gamma: shape 5, so no SNR). N ∈ {50, 200, 1000}; p ∈ {3, 10, 50, 100}. Inputs U(.5, 3), extrapolation U(3, 4); laws use their box, extended by 40%.
- **Recovery.** Strict = bench_unified.check: the MAP structure refit to the noiseless f on 2000 in-range points matches to 1e-6, with no more roots than true terms (laws: no count). Numeric = that refit's max error < 1%. All v2 numbers use the domain rule (`rule_*`).
- **Baselines.** LassoCV on x, and on x + all x_i x_j (pairs only for p ≤ 50). Their strict / numeric = an OLS refit of their support to the noiseless f. PySR was not run: not installed, no Julia.
- **Runs.** 300 sim_rand draws (seeds 0–299) and 120 rand_classic draws (seeds 50000–50119). Each draw runs in its own process with a **300 s wall / 4.5 GB budget**; an overrun is a v2 failure (`status`), with the baselines still run. `rand_drive.sh` is the per-draw driver; `python rand_report.py` builds the tables.

## Headline

| | v2 strict | v2 numeric | lasso strict / numeric | lasso+pairs strict / numeric | fixed-suite rate |
|---|---|---|---|---|---|
| rand_classic (120) | 41 (34%) | 52 (43%) | 0 / 4 | 1 / 6 | classic 212/240 (88%) |
| rand_classic, v2 noise family, SNR ≥ 10, N ≥ 200 | 20/32 (62%) | | | | classic 88% |
| sim_rand (300) | 86 (29%) | 127 (42%) | 14 / 58 | 1 / 36 | odd 15/16 |
| lin_odd closest to the odd suite (N = 1000, SNR ≥ 10, Gaussian-type noise) | 1/5 | | | | odd 15/16 |
| v2 over budget (300 s / 4.5 GB) | 92/420: 50 timeouts, 40 out of memory, 2 other crashes | | | | |

**Overfitting gap.** Under conditions close to the fixed suites (Gaussian-type noise, SNR ≥ 10, N ≥ 200), recovery is 62% on jittered classic laws against 88% on the fixed ones. Michaelis-Menten-type laws (Monod 0/4, Hill 0/4, Haldane 0/4) and Planck (0/7) fail once their constants are jittered. The odd-term suite's 15/16 does not carry over: lin_odd is 4/41 overall and 1/5 under near-odd-suite conditions. These subsets are small; the per-cell tables are below.

**Budget failures.** 51 of the 92 are NB draws (nb2 33/47 over budget), and they concentrate at N = 1000 (49) and p ≥ 50 (61). v2 at fbadc8b has no time or memory bound on Poisson-family fits to overdispersed counts at large N·p. Memory errors are in `dfast` (the deep move's context scores, (9216, 100) arrays).

## Tables (domain rule; failures count as not recovered; medians skip failures)

| suite | n | v2 strict | v2 numeric | lasso strict | lasso numeric | lasso+pairs strict | lasso+pairs numeric | v2 R2 in | v2 R2 extrap | lasso R2 extrap | v2 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rand_classic | 120 | 41/120 | 52/120 | 0/120 | 4/120 | 1/120 | 6/120 | 1.00 | 0.94 | -4.78 | 21.75 |
| rand_rand | 300 | 86/300 | 127/300 | 14/300 | 58/300 | 1/300 | 36/300 | 1.00 | 0.90 | -2.17 | 19.20 |

| fitted family (well- vs misspecified) | n | v2 strict | v2 numeric | lasso strict | lasso numeric | lasso+pairs strict | lasso+pairs numeric | v2 R2 in | v2 R2 extrap | lasso R2 extrap | v2 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| misspecified (t3 / NB / Gamma) | 164 | 33/164 | 48/164 | 3/164 | 23/164 | 1/164 | 12/164 | 0.91 | -0.46 | -4.05 | 23.65 |
| v2 family | 256 | 94/256 | 131/256 | 11/256 | 39/256 | 1/256 | 30/256 | 1.00 | 0.97 | -2.21 | 19.25 |

| function family | n | v2 strict | v2 numeric | lasso strict | lasso numeric | lasso+pairs strict | lasso+pairs numeric | v2 R2 in | v2 R2 extrap | lasso R2 extrap | v2 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| law | 44 | 20/44 | 21/44 | 0/44 | 0/44 | 0/44 | 0/44 | 1.00 | 0.77 | -3.35 | 25.60 |
| lin_odd | 41 | 4/41 | 9/41 | 0/41 | 1/41 | 0/41 | 1/41 | 1.00 | 0.86 | -1.32 | 21.90 |
| mult_log | 66 | 13/66 | 29/66 | 2/66 | 5/66 | 0/66 | 4/66 | 1.00 | 0.97 | -4.50 | 25.95 |
| periodic | 48 | 17/48 | 19/48 | 0/48 | 0/48 | 0/48 | 0/48 | 0.99 | 0.91 | -6.65 | 22.40 |
| rational | 59 | 5/59 | 22/59 | 0/59 | 11/59 | 0/59 | 7/59 | 1.00 | 0.92 | -1.34 | 17.40 |
| sparse_lin | 42 | 27/42 | 27/42 | 12/42 | 41/42 | 1/42 | 24/42 | 0.99 | 0.95 | 0.88 | 10.95 |

| noise family | n | v2 strict | v2 numeric | lasso strict | lasso numeric | lasso+pairs strict | lasso+pairs numeric | v2 R2 in | v2 R2 extrap | lasso R2 extrap | v2 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gamma5 | 39 | 11/39 | 13/39 | 1/39 | 6/39 | 1/39 | 2/39 | 0.85 | -2.84 | -4.12 | 7.95 |
| hetero1 | 58 | 18/58 | 27/58 | 5/58 | 10/58 | 1/58 | 8/58 | 1.00 | 0.97 | -2.41 | 16.35 |
| hetero|f| | 52 | 21/52 | 29/52 | 1/52 | 8/52 | 0/52 | 7/52 | 1.00 | 0.97 | -1.45 | 18.60 |
| lognormal | 34 | 11/34 | 18/34 | 2/34 | 9/34 | 0/34 | 5/34 | 1.00 | 0.97 | -1.75 | 15.70 |
| nb10 | 39 | 2/39 | 7/39 | 1/39 | 5/39 | 0/39 | 3/39 | 0.68 | -52.78 | -4.85 | 106.30 |
| nb2 | 47 | 1/47 | 2/47 | 1/47 | 8/47 | 0/47 | 5/47 | -0.67 | -59.43 | -6.25 | 62.00 |
| normal | 59 | 24/59 | 30/59 | 2/59 | 6/59 | 0/59 | 4/59 | 1.00 | 0.97 | -2.37 | 21.80 |
| poisson | 53 | 20/53 | 27/53 | 1/53 | 6/53 | 0/53 | 6/53 | 1.00 | 0.98 | -2.11 | 22.50 |
| t3 | 39 | 19/39 | 26/39 | 0/39 | 4/39 | 0/39 | 2/39 | 1.00 | 0.99 | -0.91 | 29.20 |

| SNR | n | v2 strict | v2 numeric | lasso strict | lasso numeric | lasso+pairs strict | lasso+pairs numeric | v2 R2 in | v2 R2 extrap | lasso R2 extrap | v2 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 98 | 32/98 | 47/98 | 0/98 | 13/98 | 0/98 | 8/98 | 1.00 | 0.98 | -2.89 | 25.70 |
| 2 | 100 | 19/100 | 26/100 | 5/100 | 18/100 | 1/100 | 10/100 | 0.99 | -0.18 | -2.51 | 22.30 |
| 5 | 86 | 27/86 | 37/86 | 2/86 | 12/86 | 0/86 | 11/86 | 1.00 | 0.88 | -2.51 | 19.20 |
| 50 | 97 | 38/97 | 56/97 | 6/97 | 13/97 | 0/97 | 11/97 | 1.00 | 1.00 | -2.38 | 26.50 |
| shape5 | 39 | 11/39 | 13/39 | 1/39 | 6/39 | 1/39 | 2/39 | 0.85 | -2.84 | -4.12 | 7.95 |

| N | n | v2 strict | v2 numeric | lasso strict | lasso numeric | lasso+pairs strict | lasso+pairs numeric | v2 R2 in | v2 R2 extrap | lasso R2 extrap | v2 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 150 | 49/150 | 67/150 | 5/150 | 23/150 | 0/150 | 16/150 | 1.00 | 0.98 | -1.94 | 47.70 |
| 200 | 145 | 49/145 | 73/145 | 7/145 | 20/145 | 1/145 | 17/145 | 1.00 | 0.95 | -2.77 | 18.70 |
| 50 | 125 | 29/125 | 39/125 | 2/125 | 19/125 | 1/125 | 9/125 | 0.99 | -0.03 | -3.77 | 10.60 |

| p | n | v2 strict | v2 numeric | lasso strict | lasso numeric | lasso+pairs strict | lasso+pairs numeric | v2 R2 in | v2 R2 extrap | lasso R2 extrap | v2 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 74 | 13/74 | 20/74 | 1/74 | 15/74 | 1/74 | 15/74 | 1.00 | 0.94 | -2.70 | 10.65 |
| 4-11 | 135 | 51/135 | 64/135 | 3/135 | 13/135 | 0/135 | 6/135 | 0.99 | 0.88 | -2.81 | 22.35 |
| 50 | 48 | 10/48 | 15/48 | 1/48 | 11/48 | 0/48 | 1/48 | 1.00 | 0.83 | -2.89 | 17.80 |
| <=3 | 163 | 53/163 | 80/163 | 9/163 | 23/163 | 1/163 | 20/163 | 1.00 | 0.93 | -2.52 | 19.80 |

| odd-term type (lin_odd / rational / periodic) | n | v2 strict | v2 numeric | lasso strict | lasso numeric | lasso+pairs strict | lasso+pairs numeric | v2 R2 in | v2 R2 extrap | lasso R2 extrap | v2 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exp | 4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0.88 | -3.32 | -2.53 | 1.90 |
| exp+grav | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | -0.43 | -120.90 | -94.86 | 2.70 |
| exp+hill | 2 | 0/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1.00 | 0.97 | -1.94 | 76.50 |
| exp+ln | 2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1.00 | 0.25 | 0.02 | 25.00 |
| exp+sin | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | - | - | -0.62 | - |
| grav | 2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | - | - | -7.45 | - |
| grav+grav | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | - | - | -12.58 | - |
| grav+hill | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | - | - | -9.05 | - |
| grav+prod | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | - | - | -1.32 | - |
| grav+ratio | 2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | - | - | -101.61 | - |
| hill | 60 | 5/60 | 23/60 | 0/60 | 11/60 | 0/60 | 7/60 | 1.00 | 0.93 | -1.33 | 17.60 |
| hill+pow | 2 | 0/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1.00 | 0.01 | 0.02 | 19.40 |
| hill+ratio | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | - | - | -6.28 | - |
| ln | 4 | 1/4 | 1/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0.99 | 0.86 | 0.03 | 20.35 |
| ln+prod | 1 | 0/1 | 1/1 | 0/1 | 0/1 | 0/1 | 0/1 | 1.00 | 0.99 | -1.41 | 22.50 |
| ln+ratio | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 1.00 | 0.97 | 0.59 | 181.60 |
| pow | 5 | 1/5 | 2/5 | 0/5 | 1/5 | 0/5 | 1/5 | 0.99 | 0.84 | 0.82 | 9.10 |
| pow+ratio | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | - | - | -1.75 | - |
| prod+sin | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0.99 | 0.98 | -6.14 | 42.10 |
| ratio | 1 | 1/1 | 1/1 | 0/1 | 0/1 | 0/1 | 0/1 | 1.00 | 1.00 | 0.82 | 112.30 |
| ratio+sin | 1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0.94 | 0.67 | -0.70 | 21.90 |
| sin | 53 | 18/53 | 20/53 | 0/53 | 0/53 | 0/53 | 0/53 | 0.99 | 0.84 | -5.76 | 22.10 |

function family x noise family (v2 strict, rule)

| family | gamma5 | hetero1 | hetero|f| | lognormal | nb10 | nb2 | normal | poisson | t3 |
|---|---|---|---|---|---|---|---|---|---|
| law | 5/14 | 8/25 | 9/22 | 3/11 | 1/16 | 1/14 | 14/29 | 11/21 | 9/12 |
| lin_odd | 1/5 | 0/4 | 0/2 | 0/2 | 0/2 | 0/4 | 1/8 | 1/7 | 1/7 |
| mult_log | 2/4 | 0/10 | 3/10 | 1/5 | 0/8 | 0/8 | 2/5 | 2/10 | 3/6 |
| periodic | 1/7 | 3/5 | 3/5 | 0/3 | 1/3 | 0/7 | 3/4 | 2/6 | 4/8 |
| rational | 0/5 | 0/5 | 1/8 | 0/6 | 0/7 | 0/7 | 1/10 | 1/6 | 2/5 |
| sparse_lin | 2/4 | 7/9 | 5/5 | 7/7 | 0/3 | 0/7 | 3/3 | 3/3 | 0/1 |

domain rule pick by noise family: {'gamma5': {'lognormal': 38, None: 1}, 'hetero1': {'normal': 32, None: 6, 'lognormal': 20}, 'hetero|f|': {'normal': 26, 'lognormal': 21, None: 5}, 'lognormal': {'lognormal': 22, None: 6, 'normal': 6}, 'nb10': {'poisson': 21, None: 18}, 'nb2': {None: 33, 'poisson': 14}, 'normal': {'normal': 50, None: 9}, 'poisson': {'poisson': 43, None: 10}, 't3': {'normal': 33, 'lognormal': 2, None: 4}}
coefficient rel. error (strict runs, median): 0.11 | generating-noise fit strict: 117/420

## Caveats (what is approximate or not done)
- **Run history.** The first pass ran with multithreaded BLAS: `bench_rand` imported numpy before `bench_unified` set `OMP_NUM_THREADS=1`, so 4 workers used ~10 cores. All 100 failed rows from that pass were rerun single-threaded with the same budget: 8 then finished, 92 still fail. About 130 rows that completed during the oversubscribed period have inflated `secs`; their recovery is unaffected.
- **Lasso strict.** It requires |support| ≤ number of true terms. LassoCV overselects, so its strict rate is low by construction; its numeric rate is the fairer comparison (sparse_lin: lasso 41/42 numeric vs v2 27/42). Positive inputs make x_i x_j nearly collinear with x_i, which hurts lasso+pairs.
- **Numeric masking.** The 1% numeric criterion can pass while a small odd term is missed (e.g. a 0.33 x/(1.27 + x) term beside large linear terms).
- **rand_classic simplifications.**
  - Only floats and ints > 4 inside each law are jittered, plus an overall amplitude. Small ints (exponents, prefactors like the 2 in 2 S) stay fixed.
  - The "drop a removable term" variant is not implemented; only "add one linear term" (p = .3).
  - Positive families add an intercept when f ≤ 0 somewhere, which changes the law.
- **Strict for laws.** No term-count check (the true root count is not tabulated).
- **Sample size.** Cells in the family × noise table have 1–29 draws, so differences of a few draws are noise.
