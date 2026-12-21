# Structure-mass calibration (graph v2, classic suite)

Code: `calib_mass.py` (66 lines, uses graph_eml.py / bench_unified.py from graph-v2 fa6b1a6 unchanged; Zellner-Siow is set by replacing `G.Model.lev` in the driver).
Runs: 34 classic targets x {1%, 5%} noise x 3 seeds = 204, generating (normal) noise. `results/mass_gN.jsonl`, `results/mass_zs.jsonl`,
`results/mass_zs_long.jsonl` (Planck + relativistic, 200 sweeps x 8 chains). Figure: `figures/structure_mass.png` (family mass, g = N vs ZS).

Masses: `mass` = MAP state over every scored state (as bench_unified); `mass_fam` = same, snapped and free-constant forms of the MAP structure merged;
`mass_visited` = family mass renormalised over the visited states only.

## Reliability (bin mean reported -> fraction recovered (runs))

| evidence | mass | recovered | Brier | ECE | bins of `mass_fam` |
|---|---|---|---|---|---|
| g = N, state mass | 0.77 | 0.917 | 0.131 | 0.159 | (state) 0.52->0.95, 0.86->0.83, 0.97->0.98 |
| g = N, family mass | 0.82 | 0.917 | 0.096 | 0.092 | 0.35->0.64 (11), 0.53->0.91 (22), 0.69->0.87 (31), 0.88->0.90 (50), 0.97->0.98 (90) |
| Zellner-Siow, state | 0.87 | 0.917 | 0.087 | 0.113 | |
| Zellner-Siow, family | 0.89 | 0.917 | 0.080 | 0.096 | 0.30->0.00 (3), 0.52->0.80 (15), 0.68->0.96 (23), 0.88->0.93 (30), 0.99->0.94 (133) |

90% coverage: constants 0.945 (g = N) / 0.957 (ZS); new-y prediction intervals 0.903 / 0.903 (MAP structure, delta method, both noise levels alike).

## Causes tested
1. Visited-only normalisation: not a cause on v2 (v2 normalises over all ~1000 scored states; visited-only gives the same bins).
2. Equivalent graphs counted separately: a cause of the under-confidence. Merging snapped / free forms of one structure cuts g = N Brier 0.131 -> 0.096, ECE 0.159 -> 0.092.
3. Laplace error: not a cause. Grid integral vs Laplace on the true states: 0.007 nats (Bateman), 0.028 nats (Haldane) (`calib_mass.py laplace`).
   Most over-confident MAPs have no free constants (closed-form evidence).
4. g = N vs Zellner-Siow: a real cause, and ZS fixes the part it can. Under g = N the hand-written truth scores below the wrong MAP in 10/12 failures
   (Planck, relativistic): the log(1 + N rss / zz) floor under-penalises small misfits. Under ZS the truth outscores the MAP in all 6 failures at 1% noise
   (+4.5 to +80 nats). At 5% noise the truth still loses by 1.8-14 nats: the approximant (max error 0.5-5%) fits within the noise with fewer bits, so
   preferring it is coherent Bayes, not a defect.
5. Search (new): the remaining over-confident failures under ZS are truths the chains never score, so they carry no mass. 5x sweeps and 2x chains
   find none of them (0/12). Planck's true root ln(c + exp(x1/x2)) is in the 106k-entry library but the single-root screen drops it from the pool
   (alone it looks like the cheaper x1/x2; it helps only paired with ln x1); a 3x larger keep still drops it. Relativistic's ln(c - (v/c)^2) is
   outside the level-2 grammar. This is the deep-search workstream's problem.

## Verdict
- Fix inside the posterior: Zellner-Siow evidence + family mass. Best Brier (0.080 vs 0.131 as reported on graph-v2 now), recovery unchanged (0.917),
  coverage unchanged (constants 0.96, predictions 0.90). Proposed for graph_eml.py (graph-v2 owns it): replace `Model.lev` with the 3-line ZS
  quadrature in calib_mass.py and report `mass_fam` in bench_unified.fit1.
- Not fixed: the top bin is still over-confident (ZS 0.99 -> 0.94, 133 runs; g = N 0.97 -> 0.98 only because g = N spreads mass onto approximants).
  ZS makes the search misses visible: every one is a truth the screen never offers. Calibration of the top bin needs pair-aware screening
  (pool entries scored jointly with the current roots, or screened against the chains' residuals as stage 2 already does for p > 12).
  No post-hoc recalibration was used.
