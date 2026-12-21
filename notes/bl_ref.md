# Reference baselines (bl-ref)
Reference packages replace the ports in `notes/baselines_fm.md`. Code: `bl_ref.py` (linreg, R via Rscript subprocess), `sisso_ref.py` + `m_pysr`/`m_sissopp` in `baselines_fm.py` (classic), tables by `bl_ref_table.py`; raw rows `results/bl_ref_*.jsonl`. bench_linreg.py is the unedited main version. 4 shared cores; PySR (4 procs) ran alongside the R/SISSO++ jobs for part of the time, so `secs` of the fast methods are inflated (up to ~2x); PySR's 120 s is its own wall-clock timeout.

## Packages
| method | package, version | install source |
|---|---|---|
| susieR | r-susier 0.14.2 (R 4.5.2) | conda-forge, Miniconda env `ref` (`~/miniconda/envs/ref`) |
| BoomSpikeSlab | r-boomspikeslab 1.2.7 (BoomSpikeSlab; Boom 0.x dependency) | conda-forge, same env |
| SISSO++ | sissopp 1.2.6 (python 3.13 bindings) | conda-forge, same env |
| PySR | pysr 2.7.3, juliacall 0.9.36 (Julia installed by juliapkg) | pip (needed host julialang-s3.julialang.org allowed by the owner; pkg.julialang.org also queried and refused, run worked) |
Miniconda installer from repo.anaconda.com. Refused hosts, no effect on results: public.telemetry.anaconda.com, repo.anaconda.cloud.

## Settings
- susier: `susie(X, y, L=10)` defaults otherwise, support = PIP > .5. `susier_Lp`: same with L = max(10, p/10) (the port's setting; added because L=10 < number of true inputs k = 12/25/50 at p = 250/500/1000). `susier_pairs`: `susie(L=10)` on [x_j, all x_a x_b] (p <= 250 and N = 50 regimes; pair matrix as in the port run, all selected products are used for prediction, largest |coef| is the reported interaction).
- boom: `lm.spike(y ~ X, niter=3000, expected.model.size=5)` (default `SpikeSlabPrior`), 500 burn-in, support = inclusion prob > .5, coefficients = posterior means.
- classic: PySR ops + - * / exp log sqrt square, maxsize 30, 120 s, serial, seed 0. SISSO++: ops add sub mult div sq sqrt exp log inv, rung 2 (rung 1 stored, rung 2 generated on the fly), SIS 100 per step (10 for one input, where only ~18 distinct features exist), dimensions 1-3, best by BIC; takes ~12 s, no wall budget (not scaled to 120 s). Scoring = `bench_classic.refit_sympy` via `job_classic`, as in baselines_fm.py. Operon in baselines_fm.md ran with 60 s, PySR with 120 s.

## Sparse linear regression (bench_linreg.REGIMES, 12 regimes x 5 seeds)
Cell = exact-support runs/runs, mean false positives, mean missed, interaction found/runs, median test R^2, median secs:
| regime | susier | susier_Lp | susier_pairs | boom |
|---|---|---|---|---|
| p100 | 5/5, fp 0.0, miss 0.0, R2 0.990, 2 s | 5/5, fp 0.0, miss 0.0, R2 0.990, 2 s | 5/5, fp 0.0, miss 0.0, R2 0.990, 11 s | 5/5, fp 0.0, miss 0.0, R2 0.990, 2 s |
| p250 | 0/5, fp 0.0, miss 2.0, R2 0.936, 3 s | 4/5, fp 0.2, miss 0.0, R2 0.990, 2 s | 0/5, fp 0.0, miss 2.0, R2 0.936, 63 s | 4/5, fp 0.2, miss 0.0, R2 0.990, 5 s |
| p500 | 0/5, fp 0.0, miss 15.0, R2 0.631, 3 s | 5/5, fp 0.0, miss 0.0, R2 0.990, 41 s | – | 5/5, fp 0.0, miss 0.0, R2 0.990, 10 s |
| p1000 | 0/5, fp 0.0, miss 40.0, R2 0.363, 4 s | 5/5, fp 0.0, miss 0.0, R2 0.990, 39 s | – | 5/5, fp 0.0, miss 0.0, R2 0.990, 16 s |
| p100_int | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.769, 3 s | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.769, 2 s | 5/5, fp 0.0, miss 0.0, int 5/5, R2 0.990, 9 s | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.769, 1 s |
| p250_int | 0/5, fp 0.0, miss 2.0, int 0/5, R2 0.859, 3 s | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.904, 3 s | 0/5, fp 0.0, miss 3.0, int 5/5, R2 0.896, 45 s | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.904, 4 s |
| p500_int | 0/5, fp 0.0, miss 15.0, int 0/5, R2 0.601, 3 s | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.943, 34 s | – | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.943, 7 s |
| p1000_int | 0/5, fp 0.0, miss 40.2, int 0/5, R2 0.343, 3 s | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.967, 37 s | – | 5/5, fp 0.0, miss 0.0, int 0/5, R2 0.967, 15 s |
| p500_n50 | 3/5, fp 0.0, miss 1.4, R2 0.987, 3 s | 3/5, fp 0.0, miss 1.4, R2 0.987, 3 s | 0/5, fp 0.0, miss 4.4, R2 0.207, 44 s | 5/5, fp 0.0, miss 0.0, R2 0.988, 8 s |
| p1000_n50 | 4/5, fp 0.0, miss 1.0, R2 0.988, 3 s | 4/5, fp 0.0, miss 1.0, R2 0.988, 9 s | 0/5, fp 0.0, miss 5.0, R2 -0.003, 92 s | 5/5, fp 0.0, miss 0.0, R2 0.989, 14 s |
| p500_n50_int | 0/5, fp 0.0, miss 3.0, int 0/5, R2 0.430, 3 s | 0/5, fp 0.0, miss 3.0, int 0/5, R2 0.430, 3 s | 0/5, fp 0.0, miss 4.8, int 0/5, R2 -0.001, 28 s | 0/5, fp 0.0, miss 2.8, int 0/5, R2 0.302, 8 s |
| p1000_n50_int | 0/5, fp 0.2, miss 4.2, int 0/5, R2 0.116, 3 s | 0/5, fp 0.2, miss 4.2, int 0/5, R2 0.116, 6 s | 0/5, fp 0.0, miss 5.0, int 0/5, R2 -0.026, 88 s | 0/5, fp 0.2, miss 4.2, int 0/5, R2 0.121, 13 s |

## Classic 40 equations (2 noise levels x 3 seeds = 240 runs)
| method | recovered | 5% noise, seed 0 | median const. rel. err (recovered) | median R^2 | median s |
|---|---|---|---|---|---|
| pysr | 143/240 | 20/40 | 0.0010 | 1.0000 | 120.5 |
| sissopp | 73/240 | 11/40 | 0.0023 | 0.9996 | 12.4 |

Per run: PySR recovers 143, SISSO++ 73; both 69, PySR only 74, SISSO++ only 4. For reference (baselines_fm.md): Operon 97/240 (16/40), SISSO-style port 73/240 (12/40), ours (macro grammar) 211/240 (34/40). PySR is the strongest baseline here but still behind ours.

## Port vs reference
- SuSiE: with the same L as the port (susier_Lp) the reference reproduces the port at p <= 1000, N = 2000 (exact 5/5 except p250 4/5, as the port). Default L=10 (what the task asked) is *worse*: it cannot place more than 10 effects, so 0/5 at p250 (k=12), p500 (k=25), p1000 (k=50). At N = 50, p > n the reference is better than the port (p500_n50 3/5, p1000_n50 4/5 vs 0/5 with 4-13 false inputs; likely the prior-variance estimation and credible-set purity the port lacks (not tested); the misses are 1-2 inputs, fp = 0). With pairs, the reference matches the port at p100 (5/5, interaction 5/5), but at p250 is 0/5 at L=10 (port, L=25: 4/5 at p250, 4/5 p250_int), and at N = 50 it finds nothing (0/5, R^2 ~ 0), as the port did.
- Spike-and-slab: BoomSpikeSlab agrees with the NumPyro port where both ran: p100 5/5, p250 4/5 (one false input), N = 50 5/5 on p500/p1000; no interaction found by either on `_int` regimes (linear inputs only), nothing exact on `_n50_int`. BoomSpikeSlab also ran at p >= 500, N = 2000, where the port did not: 5/5 exact at p500 and p1000, with and without the interaction, at 10-16 s.
- SISSO: SISSO++ recovers 73/240, identical in count to the SISSO-style port (73/240); at 5%/seed 0 11/40 vs 12/40. Both are far below PySR (143) and ours (211).
- PySR vs Operon: 143/240 (20/40) vs 97/240 (16/40), with twice the budget (120 s vs 60 s).

## Caveats
SISSO++ rung 2 only, no time-matched run at 120 s (a rung-3 search would be larger and was not tried). `bl_ref.py` interaction scoring uses the largest-|coef| selected product. The first SISSO++ launch crashed on single-input equations (n_sis_select too large); fixed and rerun, earlier rows deduplicated by key.
