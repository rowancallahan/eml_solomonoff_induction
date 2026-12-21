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

# Part 2: heteroscedastic intervals and the outlier domain-rule pick (stress branch 808ba69)

Code: `calib_hetero.py` (60 lines). Note: stress.md's "90% cov" is coverage of the true *coefficients*, not prediction intervals; both are checked here.
Data = stress.py `hetero` (sd ∝ |f|) on the true 5-input support, 400 seeds per N (the stress cell has 25 intervals, se ~.07). v2 found the exact support
in 5/5 hetero runs at p500_n50, and its interval for a linear top-0 graph is exactly the OLS interval, so the true support reproduces v2's intervals.

| noise | N | ols = v2 | exact g = N posterior | HC3 sandwich | variance root | pred. ols | pred. var | pred. ols, top third of mu | pred. var, top third | var model chosen (log BF > 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| sd ∝ abs(f) (stress) | 50 | 0.84 | 0.98 | 0.91 | 0.86 | 0.89 | 0.87 | 0.73 | 0.87 | 0.97 (median +17) |
| sd ∝ abs(f) (stress) | 2000 | 0.84 | 0.85 | 0.90 | **0.58** | 0.91 | 0.90 | 0.74 | 0.90 | 1.00 (+1251) |
| sd ∝ sqrt(f² + rms²/4) | 50 | 0.85 | 0.98 | 0.91 | 0.84 | 0.90 | 0.86 | 0.75 | 0.88 | 0.36 (-2) |
| sd ∝ sqrt(f² + rms²/4) | 2000 | 0.86 | 0.87 | 0.90 | 0.89 | 0.91 | 0.90 | 0.77 | 0.90 | 1.00 (+430) |
| constant (control) | 50 | 0.90 | 0.99 | 0.91 | 0.87 | 0.89 | 0.86 | 0.89 | 0.88 | 0.00 (-13) |
| constant (control) | 2000 | 0.89 | 0.90 | 0.89 | 0.89 | 0.90 | 0.90 | 0.90 | 0.90 | 0.00 (-14) |

Variance root: Normal(mu, e^{2a} (c + mu²)), i.e. log sd = a + ln(c + sq(mu)) / 2: one extra EML root on the output with one free constant (its bits and a
1/2 log N charge are subtracted in the log BF), MLE + Laplace. Numbers: `python calib_hetero.py hetero [FLOOR]` with FLOOR 0, .25, 1e6.

- Cause: the constant-variance likelihood. Not the structure (true support gives the same 0.84) and not Laplace (linear Normal graph: Laplace = OLS).
  The stress 0.72 at p500_n50 is 0.84 plus small-sample noise (25 intervals). Marginal prediction coverage is fine (0.89-0.91); the misses are conditional:
  0.73-0.77 where |mu| is large.
- Fix inside the posterior: a variance root log sd = a + ln(c + mu²)/2. The evidence picks it when the data are heteroscedastic (N = 2000: 400/400)
  and never on constant noise (0/800). It fixes the conditional prediction intervals (top third 0.74 -> 0.90) and, when the noise has a floor, the
  coefficients (0.86 -> 0.89, as good as HC3 without a sandwich). At N = 50 the evidence is undecided for the floored case and coverage stays ~0.85.
- Not fixed: the stress generator sd ∝ abs(f) is degenerate (zero noise on the plane f = 0). There the variance model draws information about b from the
  noise scale near f = 0, the posterior of b is far from Gaussian, and Laplace intervals cover 0.58 (0.57 even when the optimiser starts at the truth;
  multi-start was needed because the likelihood is multimodal). An exact sampler over (b, a, c) would be needed; HC3 gets 0.90 but is not a posterior.
- Side finding: the exact g = N posterior over-covers at N = 50 (0.98-0.99 even on constant noise): its scale includes zz / (1 + g), which is large at
  small N. v2 reports the OLS / Laplace se, not this.
- Proposal (graph-v2 / noise workstream, "learned noise" is later work by the standing decisions): an optional `normal_var` noise term with the
  variance root above; evidence compared like the other families.

## Outliers: LogNormal chosen in 1/5 (outliers+pos, p500_n50, seed 3)  (`python calib_hetero.py rule`)
| family | MAP | max log-lik on y (scipy) | lev | logZ |
|---|---|---|---|---|
| Normal | empty graph (support lost to 4 outliers of ±5 sd(f)) | -144.57 | -144.81 | -145.15 |
| LogNormal | inv(x462) + x403 (spurious) | -115.38 | -124.24 | -144.79 |

- The comparison is correct. The Jacobian -sum ln y is in `Model.c0`, and lev_LN(exp(a + b roots)) = lev_N(ln y, same roots) - sum ln y holds to 0.0.
  Both evidences are on the y scale and sit below the scipy maximum log-likelihood on y by a plausible Occam charge.
- The pick is a 0.36-nat near-tie between two wrong models: neither Normal nor LogNormal describes ±5 sd outliers at N = 50, and both lose the true support.
  After the +pos shift the negative outlier sits at y = 1, so LogNormal explains it with one spurious root. That is a failure of the noise set (no
  heavy-tailed family), not of the evidence comparison. A Student-t family would be the principled fix.
