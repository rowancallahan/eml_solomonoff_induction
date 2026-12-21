# Structure-mass calibration (graph v2, classic suite)

**Correction (2026-12-21).** The first version of this note reported 204 runs as if they were the whole suite. They were not: every shard had crashed on an assert in
`calib_mass.py` (the hand-written truth of competitive inhibition did not converge from the default start), so 36 of 240 runs per evidence type were missing: competitive
inhibition, Lineweaver-Burk, Haldane, Henderson-Hasselbalch, Nernst, Bateman. Three of these fail often, so the numbers were too good. All 240 runs are now in; the table replaces the old one.

| | recovered | Brier | ECE |
|---|---|---|---|
| g = N, state mass (graph-v2 as is) | 0.854 (was 0.917) | 0.150 (was 0.131) | 0.144 (was 0.159) |
| g = N, family mass | 0.854 | 0.120 (was 0.096) | 0.079 (was 0.092) |
| Zellner-Siow, state mass | 0.863 (was 0.917) | 0.112 (was 0.087) | 0.097 (was 0.113) |
| Zellner-Siow, family mass | 0.863 | 0.109 (was 0.080) | 0.087 (was 0.096) |

Bins of the family mass, reported -> recovered (runs):
- g = N: 0.33->0.50 (14), 0.53->0.81 (26), 0.70->0.80 (40), 0.88->0.81 (63), 0.97->0.98 (96)
- ZS: 0.32->0.00 (5), 0.51->0.71 (17), 0.69->0.83 (30), 0.88->0.83 (41), 0.99->0.93 (147)

90% coverage: constants 0.947 (g = N) / 0.953 (ZS); new y 0.902 / 0.902.

Code: `calib_mass.py` (graph_eml.py / bench_unified.py of graph-v2 fa6b1a6 unchanged; ZS replaces `G.Model.lev` in the driver). 40 targets x {1%, 5%} x 3 seeds, normal noise.
`mass` = MAP state over every scored state; `mass_fam` = snapped and free-constant forms of the MAP structure merged; `mass_visited` = family mass over visited states only.
`results/mass_gN.jsonl`, `results/mass_zs.jsonl`, `results/mass_zs_long.jsonl` (Planck + relativistic, 200 sweeps x 8 chains). Figure: `figures/structure_mass.png`.

## Causes tested
1. Visited-only normalisation: not a cause on v2 (it already normalises over all scored states).
2. Equivalent graphs counted separately: a cause, and the largest single gain: Brier 0.150 -> 0.120, ECE 0.144 -> 0.079 under g = N.
3. Laplace error: not a cause on the two true states checked (0.007 nats Bateman, 0.028 Haldane; `calib_mass.py laplace`).
4. g = N: a cause at low noise. Of the 30 failures with a hand-written truth, the truth scores below the wrong MAP in 22 under g = N; under ZS in 12 of 28.
   At 1% noise the truth is on top in 5/15 failures under g = N and in 12/13 under ZS (exception: Haldane, -12.9 nats). At 5% noise it still loses in 11/15 under ZS
   (by 1.8 to 19 nats): the approximant fits within the noise with fewer bits, which is coherent Bayes.
5. Search: in 16 of the 28 ZS failures the truth outscores the reported MAP and was never scored, so it carries no mass. 5x sweeps and 2x chains find 0/12 on Planck +
   relativistic. Planck's true root ln(c + exp(x1/x2)) is in the library but the single-root screen drops it; relativistic's ln(c - (v/c)^2) is outside the level-2 grammar.

## Verdict
- Merging the forms of a structure is a clear fix inside the posterior. ZS on top of it is a mixed result: it ranks the truth correctly at low noise, but Brier moves only
  0.120 -> 0.109, ECE gets slightly worse (0.079 -> 0.087) and the top bin becomes over-confident (0.99 -> 0.93, 147 runs; g = N: 0.97 -> 0.98, 96 runs), because
  search misses now get mass near 1. ZS is worth adopting only together with a search that scores those truths.
- No post-hoc recalibration was used.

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
