# External baselines (baselines_fm.py)
Everything here is run by `baselines_fm.py` (usage in its docstring); raw rows in `results/fm_*.jsonl`. Ours = macro grammar / autofe numbers from the existing `results/classic_macro.jsonl`, `results/autofe_*.jsonl` (same seeds). Machine: 4 shared CPU cores, 1 thread per run, timings +-30%.
Scope: TabPFN, Chronos, BMS on the remaining classic runs and the single-variable/ODE baselines were moved to other runners (branches bl-tabpfn, bl-chronos, bl-bms, bl-sr); the `tab`/`ts` code paths in the script are untested leftovers and no TabPFN/Chronos results are reported here.

## Methods and fixed budgets
| method | what | budget |
|---|---|---|
| Operon (pyoperon 0.6.2) | GP SR, stands in for PySR (Julia hosts blocked); ops add sub mul div exp log sqrt square; length <= 30 | 60 s wall, 1 thread, 10 const-opt its |
| BMS (Guimera et al., bitbucket rguimera/machine-scientist) | MCMC over expression trees, parallel tempering, MDL model | 120 s wall per run (classic: variable-count prior files, npar 3-10) |
| autofeat 2.1.1 | feature expansion (2 steps) + L1 selection, default settings | none (3-20 s; ~3 min at p=10, N=1000, so only seed 0 there) |
| SISSO-style (ours) | SISSO++ is not pip-installable. Fallback: {+,-,*,/,exp,log,sqrt,^2} features x 2 rounds, SIS (|corr|) to top K=1000, exact l0 for 1-2 descriptors over all K, 3 over a top-150 + 50 residual-correlated pool, greedy 4-6, dimension by BIC | none (1-2 s) |
Recovery: classic = `bench_classic.refit_sympy` criterion (floats refit to the noiseless f); autofe = `bench_autofe.score_run` on the term-key set. A baseline's returned expression is sympy-expanded and mapped to bench_autofe's key language (`keyset`).

## Classic 40 equations (2 noise levels x 3 seeds = 240 runs; BMS only 5% noise, seed 0 = 40 runs)
| method | recovered | 5% noise, seed 0 | median const. rel. err (recovered) | median R^2 | median s |
|---|---|---|---|---|---|
| ours (macro grammar) | 211/240 | 34/40 | 0.0031 | – | 31 |
| Operon | 97/240 | 16/40 | 0.0014 | 0.9954 | 6.9 |
| SISSO-style | 73/240 | 12/40 | 0.0015 | 0.9998 | 1.0 |
| autofeat | 24/240 | 4/40 | 0.0010 | 0.9882 | 3.1 |
| BMS | 25/40 | 25/40 | 0.0024 | 1.0000 | 120 |
Per-equation counts (same layout as `figures/classic_recovery.png`): `results/fm_classic_recovery.csv`, `figures/baselines_fm_recovery.png`.
Verdict: ours recovers the most (34/40 vs BMS 25/40 on the one setting all share, but BMS has a 4x larger time budget and is the strongest baseline). BMS gets exact recovery with high fit quality (R^2 ~ 1) and is the only baseline close to ours; Operon/SISSO/autofeat mostly return near-perfect-R^2 but structurally wrong expressions (many extra terms). BMS on the other 80% of the classic runs: not done here.

## Autofe suite (bench_autofe truths, p in {5,10} x N in {200,1000} x SNR {10,2} x seeds 0-2 = 24 cells per truth)
exact structure recovery / fraction with any false special term / median held-out R^2 (runs):
| truth | ours (autofe / macro) | SISSO-style (ours) | autofeat | Operon | BMS (Guimerà) |
|---|---|---|---|---|---|
| lin+x1x2 | 0.75 / 0.04 / 0.9995 / 4.5 (24) | 0.04 / 0.96 / 0.9985 / 2.1 (24) | 0.00 / 1.00 / 0.9913 / 11.7 (20) | 0.33 / 0.58 / 0.9955 / 11.1 (24) | 0.00 / 0.00 / 0.9936 / 120.9 (1) |
| lin+x3/x4 | 1.00 / 0.00 / 0.9992 / 6.5 (24) | 0.08 / 0.92 / 0.9981 / 1.7 (24) | 0.00 / 1.00 / 0.9932 / 13.7 (20) | 0.42 / 0.58 / 0.9964 / 10.2 (24) | 0.00 / 1.00 / 0.9939 / 120.5 (1) |
| lin+exp | 0.04 / 0.54 / 0.9991 / 5.9 (24) | 0.00 / 1.00 / 0.9974 / 1.5 (24) | 0.00 / 1.00 / 0.9935 / 14.0 (20) | 0.00 / 0.33 / 0.9964 / 9.3 (24) | 0.00 / 1.00 / 0.9994 / 120.5 (1) |
| lin+ln | 0.79 / 0.00 / 0.9992 / 3.9 (24) | 0.12 / 0.88 / 0.9978 / 1.6 (24) | 0.00 / 1.00 / 0.9948 / 14.8 (20) | 0.12 / 0.25 / 0.9905 / 9.3 (24) | – |
| single-exp | 0.29 / 0.71 / 0.9994 / 11.5 (24) | 0.00 / 1.00 / 0.9989 / 1.6 (24) | 0.00 / 1.00 / 0.9965 / 10.3 (20) | 0.50 / 0.50 / 0.9990 / 8.7 (24) | – |
| gravity | 0.96 / 0.00 / 1.0000 / 9.4 (24) | 0.29 / 0.71 / 0.9986 / 1.5 (24) | 0.00 / 1.00 / 0.9674 / 17.4 (20) | 0.50 / 0.50 / 0.9979 / 8.6 (24) | – |
| control | 0.92 / 0.00 / 0.9997 / 1.5 (24) | 0.17 / 0.83 / 0.9992 / 1.5 (24) | 0.00 / 1.00 / 0.9872 / 9.9 (20) | 0.58 / 0.04 / 0.9928 / 9.6 (24) | – |
| all | 0.68 / 0.18 / 0.9995 / 5.9 (168) | 0.10 / 0.90 / 0.9984 / 1.6 (168) | 0.00 / 1.00 / 0.9909 / 12.6 (140) | 0.35 / 0.40 / 0.9964 / 11.1 (168) | 0.00 / 0.67 / 0.9939 / 120.5 (3) |

BMS: only 3 early runs (p=5, N=200), not comparable. autofeat skipped seeds 1-2 at p=10, N=1000.
Verdict: our autofe is clearly ahead (68% exact, 18% false-special) vs Operon 35% / 40%, SISSO-style 10% / 90%, autofeat 0% / 100%. The baselines predict well (held-out R^2 0.99-0.998) but add many spurious terms (mean # wrong terms: SISSO-style 2.8, autofeat 13, Operon 1.3, ours 0.26). Exceptions where ours is weak: lin+exp (4% exact) and single-exp (29%); Operon gets 50% on single-exp and 58% on control.

## Sparse linear regression at scale (bench_linreg.REGIMES, 5 seeds each)
Budget: 120 s wall per fit for BMS / Operon / gplearn (gplearn has no time limit: warm-start generations of population 500 until the budget is spent). Operon: add sub mul div only. BMS: all x_j passed as variables, but Prior files exist only up to nv=39, so the nv=39/np=39 prior is used for every p (deviation), npar=10. BMS memory grows to >7 GB per worker at p >= 500 with N = 2000; the p500/p1000 BMS runs are incomplete (see counts).
Other methods: LassoCV (5-fold), ElasticNetCV (l1_ratio .1/.5/.9/.99), oracle OLS (true support, plus the true interaction feature when present), lasso at lambda_1se (largest lambda within 1 SE of the CV minimum, refit by lasso), lasso stability selection (50 half-samples, lambdas >= lambda_CV, selection frequency >= .6, OLS refit), and SuSiE.
SuSiE: `pip install pysusie` was refused by the environment, so SuSiE is my short numpy IBSS port (`susie()` in baselines_fm.py): L = max(10, p/10) single effects, standardised X, fixed prior effect variance .2 var(y), residual variance re-estimated, support = PIP > .5. No prior-variance optimisation or purity filter (simplification vs susieR). A spike-and-slab/BVS sampler: none found pip-installable, skipped.
Expressions from BMS/Operon/gplearn are expanded; terms that are neither linear in a single x_j nor a single product x_a x_b count as false positives; the largest product is the candidate interaction. Lasso/enet/SuSiE/stability use linear inputs only (interaction always false).
Cell = exact-support runs/runs, mean false positives, mean missed, interaction found/runs, median test R^2:
| regime | lasso | enet | ols_oracle | operon | gplearn | bms | susie | lasso_1se | lasso_stab |
|---|---|---|---|---|---|---|---|---|---|
| p100 | 0/5, fp 16.4, miss 0.0, R2 0.990 | 0/5, fp 16.0, miss 0.0, R2 0.990 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 1/5, fp 0.0, miss 1.0, R2 0.865 | 0/5, fp 0.2, miss 2.6, R2 0.622 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 4/5, fp 0.4, miss 0.0, R2 0.990 | 0/5, fp 10.0, miss 0.0, R2 0.990 |
| p500 | 0/5, fp 52.0, miss 0.0, R2 0.989 | 0/5, fp 60.2, miss 0.0, R2 0.989 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 0/5, fp 28.2, miss 5.8, R2 0.919 | 0/5, fp 0.0, miss 15.2, R2 0.465 | 0/5, fp 0.0, miss 23.0, R2 0.089 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 0/5, fp 14.0, miss 0.0, R2 0.989 | 0/5, fp 19.6, miss 0.0, R2 0.989 |
| p1000 | 0/5, fp 121.4, miss 0.0, R2 0.989 | 0/5, fp 129.0, miss 0.0, R2 0.989 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 0/5, fp 21.4, miss 32.2, R2 0.419 | 0/5, fp 0.0, miss 39.6, R2 0.281 | – | 5/5, fp 0.0, miss 0.0, R2 0.990 | 0/5, fp 56.2, miss 0.0, R2 0.989 | 0/5, fp 30.8, miss 0.0, R2 0.989 |
| p100_int | 0/5, fp 11.0, miss 0.0, int 0/5, R2 0.766 | 0/5, fp 11.0, miss 0.0, int 0/5, R2 0.766 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 2/5, fp 0.0, miss 1.0, int 0/5, R2 0.662 | 0/5, fp 0.6, miss 3.0, int 0/5, R2 0.407 | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.769 | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.747 | 0/5, fp 7.0, miss 0.0, int 0/5, R2 0.767 |
| p500_int | 0/5, fp 51.8, miss 0.0, int 0/5, R2 0.941 | 0/5, fp 53.4, miss 0.0, int 0/5, R2 0.941 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 0/5, fp 31.2, miss 6.0, int 2/5, R2 0.823 | 0/5, fp 0.0, miss 15.2, int 0/5, R2 0.484 | 0/5, fp 0.2, miss 22.6, int 0/5, R2 0.109 | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.943 | 0/5, fp 5.0, miss 0.0, int 0/5, R2 0.938 | 0/5, fp 17.0, miss 0.0, int 0/5, R2 0.943 |
| p1000_int | 0/5, fp 115.8, miss 0.0, int 0/5, R2 0.964 | 0/5, fp 121.4, miss 0.0, int 0/5, R2 0.964 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 0/5, fp 33.4, miss 30.8, int 0/5, R2 0.500 | 0/5, fp 0.0, miss 38.6, int 0/5, R2 0.280 | – | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.967 | 0/5, fp 47.8, miss 0.0, int 0/5, R2 0.963 | 0/5, fp 32.6, miss 0.0, int 0/5, R2 0.964 |
| p500_n50 | 0/5, fp 34.2, miss 0.0, R2 0.975 | 0/5, fp 34.6, miss 0.0, R2 0.975 | 5/5, fp 0.0, miss 0.0, R2 0.988 | 2/5, fp 0.0, miss 0.8, R2 0.952 | 0/5, fp 2.2, miss 3.2, R2 0.207 | 0/5, fp 0.2, miss 4.2, R2 0.281 | 0/5, fp 3.6, miss 0.0, R2 0.987 | 0/5, fp 8.8, miss 0.0, R2 0.969 | 0/5, fp 0.0, miss 2.2, R2 0.653 |
| p1000_n50 | 0/5, fp 31.4, miss 0.0, R2 0.956 | 0/5, fp 30.4, miss 0.0, R2 0.954 | 5/5, fp 0.0, miss 0.0, R2 0.989 | 0/5, fp 0.8, miss 2.4, R2 0.589 | 0/5, fp 3.6, miss 4.6, R2 -0.351 | – | 0/5, fp 12.6, miss 0.0, R2 0.988 | 0/5, fp 8.2, miss 0.2, R2 0.841 | 0/5, fp 0.2, miss 3.2, R2 0.317 |
| p500_n50_int | 0/5, fp 9.0, miss 1.2, int 0/5, R2 0.512 | 0/5, fp 9.6, miss 1.2, int 0/5, R2 0.509 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.988 | 0/5, fp 1.2, miss 1.6, int 2/5, R2 0.623 | 0/5, fp 2.4, miss 4.0, int 0/5, R2 -0.114 | 0/5, fp 0.4, miss 4.4, int 0/5, R2 0.216 | 0/5, fp 1.8, miss 1.2, int 0/5, R2 0.616 | 0/5, fp 2.8, miss 1.6, int 0/5, R2 0.353 | 0/5, fp 0.0, miss 3.4, int 0/5, R2 0.302 |
| p1000_n50_int | 0/5, fp 18.0, miss 1.4, int 0/5, R2 0.339 | 0/5, fp 27.8, miss 1.6, int 0/5, R2 0.254 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.989 | 0/5, fp 3.4, miss 3.0, int 0/5, R2 0.014 | 0/5, fp 4.2, miss 4.8, int 0/5, R2 -0.442 | – | 0/5, fp 16.6, miss 1.4, int 0/5, R2 0.225 | 0/5, fp 1.6, miss 4.0, int 0/5, R2 0.084 | 0/5, fp 0.2, miss 4.4, int 0/5, R2 0.035 |

BMS runs completed per regime (of 5): p100 5, p500 5, p100_int 5, p500_n50_int 5, p500_int 5, p500_n50 5; the rest (all four p1000 regimes) was stopped: BMS overshoots its 120 s budget badly at p = 1000 (one step is slow, >30 min per run observed) and workers exceed 7 GB, so those cells are missing, not failures.
Verdict: with N = 2000 exact support recovery by LassoCV/ElasticNetCV is 0 in every regime (CV lambda picks 16-120 extra inputs); lambda_1se is exact at p = 100 (4/5, 5/5 with the interaction) only, stability selection reduces but does not remove false positives. SuSiE (my port) is exact in 5/5 for all six N = 2000 regimes up to p = 1000, as good as oracle OLS on support, and runs in seconds; Operon is exact at p = 100 only (5/5) and degrades at p >= 500 (misses and false terms); gplearn and BMS fail almost everywhere. Operon finds the interaction at p = 100 and only 2/5 at p = 500. In the p > n = 50 regimes nothing is exact (best: Operon 2/5 on p500_n50); SuSiE has the best R^2 there among the selectors. Linear-input methods cannot find the interaction, so their R^2 is lower on *_int regimes (e.g. p100_int .77).

## Caveats
Single machine, time budgets are wall-clock with shared CPUs. SISSO-style is my reimplementation, not SISSO++; Operon replaces PySR. BMS comparisons use the 5%/seed-0 subset only (classic) or incomplete runs at large p (linreg).
