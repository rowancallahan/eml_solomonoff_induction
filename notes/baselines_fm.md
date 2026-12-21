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

## Sparse linear regression at scale (bench_linreg.REGIMES, 12 regimes, 5 seeds each)
Budget: 120 s wall per fit for BMS / Operon / gplearn (gplearn has no time limit: warm-start generations of population 500 until the budget is spent). Operon: add sub mul div only. BMS: all x_j passed as variables, but Prior files exist only up to nv=39, so the nv=39/np=39 prior is used for every p (deviation), npar=10; BMS needs >4-7 GB per worker at p >= 500.
Other methods and where they come from (all are my code on top of scikit-learn unless noted; see "Reference packages" below):
- LassoCV (5-fold), ElasticNetCV (l1_ratio .1/.5/.9/.99): scikit-learn. lasso_1se: largest lambda within 1 SE of the CV minimum. lasso_stab: stability selection (50 half-samples, lambdas >= lambda_CV, frequency >= .6, OLS refit), my implementation on `sklearn.lasso_path`.
- oracle OLS: true support (plus the true interaction feature when present).
- susie: my short numpy IBSS port (`susie()`): L = max(10, p/10) effects, standardised X, fixed prior effect variance .2 var(y), residual variance re-estimated, support = PIP > .5; no prior-variance optimisation or purity filter. **Port, not susieR** (see below).
- susie_pairs: the same SuSiE on [x_j, all x_a x_b], no screening by y (p=100: 5k columns, p=250: 31k). Run for p <= 250 and for the p500/p1000 N = 50 regimes. Not run for p >= 500 with N = 2000 (pair matrix > 2 GB). The p1000_n50 rows (4 of 5 seeds, 500k columns, ~37 min per run) are kept; the fifth seed was stopped.
- ss: spike-and-slab in NumPyro (`spike_slab()`): z_j ~ Bernoulli(pi), w_j ~ N(0, 2^2), beta = z w, pi ~ Beta(1, p/5), sigma ~ HalfNormal(sd y), plates over p and N; NUTS + DiscreteHMCGibbs, 1 chain, 300 warmup + 300 samples (fixed budget), support = PIP > .5. Linear inputs only. Run for p <= 250 and the N = 50 regimes; not run for p >= 500 with N = 2000.
BMS/Operon/gplearn expressions are expanded; terms that are neither linear in a single x_j nor one product x_a x_b are false positives; the largest product is the candidate interaction. Lasso/enet/SuSiE/ss/stability use linear inputs only (interaction always false).
BMS: runs per regime (of 5) {'p100': 5, 'p500': 5, 'p100_int': 5, 'p500_n50_int': 5, 'p500_int': 5, 'p500_n50': 5, 'p250': 5, 'p250_int': 5}; the four p1000 regimes were not run (one BMS step is too slow there: > 30 min per run observed), so those cells are missing, not failures.
Cell = exact-support runs/runs, mean false positives, mean missed, interaction found/runs, median test R^2:
| regime | lasso | enet | ols_oracle | operon | gplearn | bms | susie | lasso_1se | lasso_stab | susie_pairs | ss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p100 | 0/5, fp 16.4, miss 0.0, R2 0.990 | 0/5, fp 16.0, miss 0.0, R2 0.990 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 1/5, fp 0.0, miss 1.0, R2 0.865 | 0/5, fp 0.2, miss 2.6, R2 0.622 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 4/5, fp 0.4, miss 0.0, R2 0.990 | 0/5, fp 10.0, miss 0.0, R2 0.990 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 5/5, fp 0.0, miss 0.0, R2 0.990 |
| p500 | 0/5, fp 52.0, miss 0.0, R2 0.989 | 0/5, fp 60.2, miss 0.0, R2 0.989 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 0/5, fp 28.2, miss 5.8, R2 0.919 | 0/5, fp 0.0, miss 15.2, R2 0.465 | 0/5, fp 0.0, miss 23.0, R2 0.089 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 0/5, fp 14.0, miss 0.0, R2 0.989 | 0/5, fp 19.6, miss 0.0, R2 0.989 | – | – |
| p1000 | 0/5, fp 121.4, miss 0.0, R2 0.989 | 0/5, fp 129.0, miss 0.0, R2 0.989 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 0/5, fp 21.4, miss 32.2, R2 0.419 | 0/5, fp 0.0, miss 39.6, R2 0.281 | – | 5/5, fp 0.0, miss 0.0, R2 0.990 | 0/5, fp 56.2, miss 0.0, R2 0.989 | 0/5, fp 30.8, miss 0.0, R2 0.989 | – | – |
| p100_int | 0/5, fp 11.0, miss 0.0, int 0/5, R2 0.766 | 0/5, fp 11.0, miss 0.0, int 0/5, R2 0.766 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 2/5, fp 0.0, miss 1.0, int 0/5, R2 0.662 | 0/5, fp 0.6, miss 3.0, int 0/5, R2 0.407 | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.769 | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.747 | 0/5, fp 7.0, miss 0.0, int 0/5, R2 0.767 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.769 |
| p500_int | 0/5, fp 51.8, miss 0.0, int 0/5, R2 0.941 | 0/5, fp 53.4, miss 0.0, int 0/5, R2 0.941 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 0/5, fp 31.2, miss 6.0, int 2/5, R2 0.823 | 0/5, fp 0.0, miss 15.2, int 0/5, R2 0.484 | 0/5, fp 0.2, miss 22.6, int 0/5, R2 0.109 | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.943 | 0/5, fp 5.0, miss 0.0, int 0/5, R2 0.938 | 0/5, fp 17.0, miss 0.0, int 0/5, R2 0.943 | – | – |
| p1000_int | 0/5, fp 115.8, miss 0.0, int 0/5, R2 0.964 | 0/5, fp 121.4, miss 0.0, int 0/5, R2 0.964 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 0/5, fp 33.4, miss 30.8, int 0/5, R2 0.500 | 0/5, fp 0.0, miss 38.6, int 0/5, R2 0.280 | – | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.967 | 0/5, fp 47.8, miss 0.0, int 0/5, R2 0.963 | 0/5, fp 32.6, miss 0.0, int 0/5, R2 0.964 | – | – |
| p500_n50 | 0/5, fp 34.2, miss 0.0, R2 0.975 | 0/5, fp 34.6, miss 0.0, R2 0.975 | 5/5, fp 0.0, miss 0.0, R2 0.988 | 2/5, fp 0.0, miss 0.8, R2 0.952 | 0/5, fp 2.2, miss 3.2, R2 0.207 | 0/5, fp 0.2, miss 4.2, R2 0.281 | 0/5, fp 3.6, miss 0.0, R2 0.987 | 0/5, fp 8.8, miss 0.0, R2 0.969 | 0/5, fp 0.0, miss 2.2, R2 0.653 | 1/5, fp 10.6, miss 0.8, R2 0.984 | 5/5, fp 0.0, miss 0.0, R2 0.988 |
| p1000_n50 | 0/5, fp 31.4, miss 0.0, R2 0.956 | 0/5, fp 30.4, miss 0.0, R2 0.954 | 5/5, fp 0.0, miss 0.0, R2 0.989 | 0/5, fp 0.8, miss 2.4, R2 0.589 | 0/5, fp 3.6, miss 4.6, R2 -0.351 | – | 0/5, fp 12.6, miss 0.0, R2 0.988 | 0/5, fp 8.2, miss 0.2, R2 0.841 | 0/5, fp 0.2, miss 3.2, R2 0.317 | 0/4, fp 80.0, miss 3.5, R2 -0.188 | 5/5, fp 0.0, miss 0.0, R2 0.989 |
| p500_n50_int | 0/5, fp 9.0, miss 1.2, int 0/5, R2 0.512 | 0/5, fp 9.6, miss 1.2, int 0/5, R2 0.509 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.988 | 0/5, fp 1.2, miss 1.6, int 2/5, R2 0.623 | 0/5, fp 2.4, miss 4.0, int 0/5, R2 -0.114 | 0/5, fp 0.4, miss 4.4, int 0/5, R2 0.216 | 0/5, fp 1.8, miss 1.2, int 0/5, R2 0.616 | 0/5, fp 2.8, miss 1.6, int 0/5, R2 0.353 | 0/5, fp 0.0, miss 3.4, int 0/5, R2 0.302 | 0/5, fp 8.4, miss 3.4, int 0/5, R2 -0.142 | 1/5, fp 0.0, miss 1.8, int 0/5, R2 0.623 |
| p1000_n50_int | 0/5, fp 18.0, miss 1.4, int 0/5, R2 0.339 | 0/5, fp 27.8, miss 1.6, int 0/5, R2 0.254 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.989 | 0/5, fp 3.4, miss 3.0, int 0/5, R2 0.014 | 0/5, fp 4.2, miss 4.8, int 0/5, R2 -0.442 | – | 0/5, fp 16.6, miss 1.4, int 0/5, R2 0.225 | 0/5, fp 1.6, miss 4.0, int 0/5, R2 0.084 | 0/5, fp 0.2, miss 4.4, int 0/5, R2 0.035 | – | 0/5, fp 0.4, miss 2.8, int 0/5, R2 0.468 |
| p250 | 0/5, fp 36.0, miss 0.0, R2 0.990 | 0/5, fp 34.6, miss 0.0, R2 0.990 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 5/5, fp 0.0, miss 0.0, R2 0.990 | 0/5, fp 0.0, miss 5.0, R2 0.633 | 0/5, fp 0.2, miss 9.8, R2 0.247 | 4/5, fp 0.2, miss 0.0, R2 0.990 | 1/5, fp 1.6, miss 0.0, R2 0.990 | 0/5, fp 16.6, miss 0.0, R2 0.990 | 4/5, fp 0.2, miss 0.0, R2 0.990 | 4/5, fp 0.2, miss 0.0, R2 0.990 |
| p250_int | 0/5, fp 30.8, miss 0.0, int 0/5, R2 0.901 | 0/5, fp 30.6, miss 0.0, int 0/5, R2 0.901 | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990 | 1/5, fp 1.0, miss 0.0, int 5/5, R2 0.990 | 0/5, fp 0.0, miss 5.6, int 0/5, R2 0.581 | 0/5, fp 0.6, miss 10.6, int 0/5, R2 0.176 | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.904 | 3/5, fp 2.0, miss 0.0, int 0/5, R2 0.896 | 0/5, fp 14.8, miss 0.0, int 0/5, R2 0.898 | 4/5, fp 0.2, miss 0.0, int 5/5, R2 0.990 | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.904 |

Verdict (N = 2000): LassoCV/ElasticNetCV are never exact (CV lambda keeps 16-130 extra inputs); lambda_1se is exact only at p = 100; stability selection cuts but does not remove false positives. SuSiE and the NumPyro spike-and-slab are exact at p <= 250 (4/5-5/5; one seed has a single false input at p250) and SuSiE stays exact to p = 1000 (5/5), as good as oracle OLS on support. Operon is exact at p = 100 (5/5) and mostly at p250, then breaks (p500: misses and false terms). gplearn and BMS fail nearly everywhere.
Interactions: only Operon (5/5 at p100 and p250_int, 2/5 at p500_int) and SuSiE+pairs (5/5 at p100_int and p250_int, exact support 5/5 and 4/5) find the x_a x_b term; every linear-input method loses test R^2 on *_int regimes (p100_int ~ .77). With a pair dictionary SuSiE matches Operon at p <= 250 in seconds-to-30 s versus Operon's 120 s, and it is the only one that is still feasible beyond p = 250 only for N = 50, where it fails (p1000_n50: 0/4 exact, R^2 < 0).
p > n = 50: spike-and-slab is the best: 5/5 exact on p500_n50 and p1000_n50 (SuSiE 0/5 with 4-13 false inputs, lasso 0/5, Operon 2/5 and 0/5); with the interaction (*_n50_int) nothing is exact (ss 1/5 at p500).

## Reference packages (RUNNERS.md: use reference implementations, ports only when the reference cannot be installed)
| baseline | source used | status |
|---|---|---|
| Operon | pip `pyoperon` 0.6.2 | reference |
| gplearn | pip `gplearn` | reference |
| autofeat | pip `autofeat` 2.1.1 (two compatibility patches for pandas 3 / scikit-learn >= 1.8 in `m_autofeat`) | reference |
| LassoCV, ElasticNetCV, lasso_path | pip `scikit-learn` 1.10.0 | reference |
| BMS | git clone bitbucket.org/rguimera/machine-scientist (prior files only for nv <= 39) | reference |
| SISSO | SISSO++ not on PyPI; no conda/R/Julia in this container | **port** (`sisso()`): not installed |
| SuSiE | pip `pysusie` (a port of susieR): install refused by the environment's auto-mode permission check; R/conda not available | **port** (numpy IBSS): reference not installed |
| spike-and-slab | R BoomSpikeSlab / varbvs would need R + conda, not available | **port** in NumPyro, written to the coordinator's spec |
| PySR | needs Julia (hosts blocked earlier; no julia installed) | not run; Operon stands in |
Replacing the three ports needs installs that were refused (pysusie) or tools that are not here (conda, R, Julia, SISSO++); I did not work around the refusal. Needs the owner's approval.

## Caveats
Single machine, time budgets are wall-clock with shared CPUs. SISSO-style is my reimplementation, not SISSO++; Operon replaces PySR. BMS comparisons use the 5%/seed-0 subset only (classic) or incomplete runs at large p (linreg).
