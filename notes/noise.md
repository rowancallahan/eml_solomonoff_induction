# Noise: exact recovery and calibration under realistic noise

Branch `noise` (cut from graph-v2 05194ce, code fbadc8b). Sub-branches are `noise-<idea>` (git cannot hold `noise/<idea>` beside a branch `noise`).
Harness: `noise_bench.py` (`jobs`, `srb`, `af`, `gap`, `rob`, `table`, `pack`). Rows: `results/noise_*.jsonl`. Frozen holdout untouched; VAL not run.

## Diagnosis (fbadc8b)
- SRBench 0.01 (srbench rows): 19/54 solved at noise 0, 7 at 0.01. Of the 14 lost: 10 have the exact structure but unsnapped coefficients / a spurious intercept
  (the strict check rounds to 3 decimals: `4.8e-5 + 0.0794 q/(eps r)` fails), 3 a wrong structure (barmag1, predprey1/2), 1 budget.
- Cause 1, likelihood/prior: with g = N the evidence is flat in the fit once rss/zz < 1/N. Truth and approximant tie on fit, and a free coefficient costs only
  1/2 log(1+N) = 3.3 nats, less than the bits of a rational, so coefficients are never snapped.
- Cause 2, representation: (a, b) could not be snapped at all (only constants inside trees).
- autofe SNR 2 (18 cells, 14 misses, `results/noise_gap_base.jsonl`): the truth scores below the MAP in 10, search miss in 2, ties otherwise. A weak true leaf adds
  -0.7 to 6 nats of evidence (net of its g charge of 2.65-3.45) against 3.1 nats of bits; single-exp loses to `exp: x1` by 3-7 nats. The g charge alone does not
  drop the weak terms: at SNR 2 and N = 200 they are not identifiable. No variant below changes these cells.

## Variants (all logged, losers included)
| branch | change | surrogate result | verdict |
|---|---|---|---|
| noise-snap | coefficients (a, b) can be rationals (State.fix; denominators 1-4 within 5%, intercept also 0); cost LN2 (CR - CF + rat_bits); g = N | smoke only: intercept -> 0 is the only snap taken (lv1, barmag2 still unsolved) | loser: at g = N a snap never pays |
| noise-ebg | local empirical-Bayes g, g = clip(((N-1-d) - (N-1)q) / (q d), 0, 1e12), q = rss/zz, in `lev` and the fast score | smoke: solves barmag1 at 0.01, keeps I_12_5 at 0 | kept as a part |
| noise-ebsnap | both; a snapped state is scored at the g of its free form; greedy snaps | srb 11/14 (base 1), autofe SNR 2 3/18 (base 4), rand 12/30 (base 13): the two losses are wrong snaps at SNR 2 | loser |
| noise-ebsnap3 | each coefficient snap must gain 3 nats | srb 7/14, others = base | loser (too strict per step) |
| noise-ebsnapL | greedy snaps, then free the weakest snap while its leave-one-out gain < ln 10; Jacobian re-evaluates one root per constant | srb 10/14, autofe 4/18, sanity 16/16, rand 13/30, rand_classic 2/10: no loss on the surrogate | loser on the full SRBench set: see below |
| noise-ebsnapP | as ebsnapL, but the search runs at g = N; every scored state is rescored at the EB g at the end (no refit), then snaps | srb 11/14, 0 budget errors; other surrogate sets = base | loser on the full autofe grid: see below |
| noise-ebsnapS | structure, masses and logZ exactly those of the g = N search; the EB g only decides which constants / coefficients of that MAP are rationals (leave-one-out >= ln 10) | see Results | **kept, as an option: `SNAP=1`, default off** |
| noise-student | OPTIONAL `noise="student"` (t, 4 df; `ROBUST=1` adds it to the domain rule); scale and mean fitted in turn | smoke (lin+x1x2, N 200): 5% outliers of 5 sd: Normal fit misses (drops the product), Student fit exact; t(3) noise: both exact, evidence picks Student | optional, not merged, no grid run |
| (not a branch) | LM `x_scale="jac"` | no speedup | dropped |

Why ebsnapL lost: on clean data the uncapped EB g rewards every further decimal of fit with hundreds of nats, so when the truth is out of reach the search
chases ever larger approximants (strogatz_bacres1 at noise 0: 14 s -> 112 s, K 2 -> 6) and the 120 s budget is hit on 59 of 108 SRBench runs (base on the same harness: 55), with accuracy losses.
Why ebsnapP lost: ranking structures by the EB evidence charges more per free real at high SNR and prefers tied-coefficient roots (`sub(x3, x4)` for `x3 + x4`):
autofe grid SNR 10 40/60 -> 36/60 (5 lost, 1 gained), family-mass Brier .314 -> .348. (SRBench strict 16 -> 24 at noise 0, 8 -> 18 at 0.01; classic 212/240 = base; sanity 80/80.)

Leave-one-out gains at 1% noise: correct snaps 2.2-5.1 nats; a wrong snap at SNR 2 0.21; vdp1's true 10 0.27; lv1's 3 2.19 (just under ln 10: lv1 stays unsolved).

Not tried: empirical-Bayes noise estimate from replicates / residual smoothing; LM early abort (20% of LM calls hit max_nfev and take ~70% of the time);
variance root in this branch (calibration branch has it; HC3 columns here show what a robust interval gives).

## Results for the kept option (ebsnapS = `SNAP=1`), against base on the same harness and box
What it is: a formatting step. Structure, posterior masses, logZ and the domain rule are those of the unchanged model; only the reported constants change.
| set | base | SNAP=1 | note |
|---|---|---|---|
| paired DEV draws, rand-bench-2 scorer, 300 s / 4.5 GB: sim_rand 1000-1109, rule_strict | 48/110 | 47/110 | lost rand_1056 (true intercept -0.996 snapped to -1, SNR 50); by SNR 2/5/10/50/gamma 5,10,14,17,2 -> 5,10,14,16,2 |
| same, rand_classic 61000-61049 | 16/50 | 16/50 | lost 61044 (Hill K, tree constant -> 2, wrong); "gained" 61041 is budget jitter (base timed out) |
| autofe grid, 120 runs | 66/120 (SNR 10 40/60, SNR 2 26/60) | identical, 0 lost / 0 gained | Brier / ECE .314 / .247 and 90% coverage .900 (HC3 .902) both |
| SRBench 54, noise 0, both finished (16) | strict 14 | strict 14 | struct 14 = struct_pre 14 |
| SRBench 54, noise 0.01, both finished (18) | strict 4 | strict 11 | struct 13 = struct_pre 13: the structure was already exact on 13; snapping makes 7 of the 9 "exact but fails the 3-decimal check" pass |
| sanity (surrogate, 16) | 16/16 | 16/16 | Brier .018, coverage .908 (HC3 .934) both |
- struct = MAP structure with every coefficient free refits the noiseless target to 1e-6; struct_pre = the same before polish. struct == struct_pre on all 108 rows: no discovery gain.
- Wrong snaps (DEV, reported MAP, judged when the structure is exact): coefficient snaps 10 in 160 draws: 8 right, 1 wrong, 1 unjudged; tree-constant snaps that differ from base: 2 right, 1 wrong.
  None at SNR 2. Both wrong ones are true values within the data's resolution of a small rational; a prior with mass on rationals snaps those. Counts are too small for a rate by SNR.
- Cost: rescoring 0.01-0.05 s, polish < 0.1 s per fit. Wall times between runs differ by box load only (paired DEV medians 26.9 s vs 26.0 s).
- Whole-set SRBench counts (noise 0: strict 16 -> 15; 0.01: 8 -> 11) are confounded: the box was ~1.6x slower during the SNAP run (budget hits 37 / 36 vs 33 / 22).
- Not run for ebsnapS: full sanity (80) and classic (240) (stopped by the coordinator: structure equals base by construction), wide, linreg. VAL not run. Holdout untouched.
- Default off reproduces fbadc8b: 34 runs (sanity 16, autofe SNR 2 18) same keys, masses equal to 1e-6.
- Lines: graph_eml.py 401 -> 423 on noise-ebsnapS before the flag (48 lines touched against 7f6ec0d).

## What did not improve
- Exact recovery at SNR 2 (autofe lin+exp 0/10, single-exp 0/10 at SNR 2; rand SNR 2 5/22): no variant moved these; the truth is not identifiable there (see Diagnosis).
- Heteroskedastic interval coverage: only measured (HC3 column); the variance root was not ported.
- Domain-rule ties Normal / LogNormal: not examined.

## Autofe base count against results/v2_autofe200.jsonl
My base is 40/60 at SNR 10 (results/noise_autofe_base.jsonl); the report runner gets 44/60 from v2_autofe200.jsonl. The two are not the same data: cells with the same label
(truth, p, N, SNR, seed) have different true variable sets in the two files (e.g. lin+x1x2 p5 N1000 SNR2 s0: `x2, x4, x5` there, `x1, x3` here), so noise_bench.py's simulator draws differently
from the one behind v2_autofe200. On the matched labels the fits disagree in both directions (at least 15 cells, 8 against me, 7 for me). Not a difference of check or time cap.
All comparisons in this note (base vs variants) use the same draws, so they are paired. Brier / ECE here are on mass_fam (merged structure mass).

## SRBench-54 at 1% noise, plain model (speed 0de6748, no snapping), 600 reference-host seconds, 8 GB
results/srb54_noise1_0de6748.jsonl (runner srb600.py; host factor 3.05 for the first 3 rows, 2.68 after the restart; all 54 rows ok).
| | of 54 | Feynman (40) | Strogatz (14) |
|---|---|---|---|
| solved = strict check and r2_clean > .9999 | 10 | 7 | 3 |
| struct = MAP structure refits the noiseless target to 1e-6 with all coefficients free | 31 | 23 | 8 |
| accurate, r2_clean > .999 | 47 | | |
Median 69 reference s; 3 fits at the 600 s cap. 21 problems have the exact structure but fail the strict check only through unrounded constants
(e.g. `-0.999378*A_vec*q*rho_c_0/m - 0.0112103`, `12.5669*B*mom/h - 0.0192`): the same pattern as at 120 s, so more time does not close the strict gap; it is a formatting gap (see SNAP=1 above).
SNAP=1's strict count was not taken from these fits (0de6748 has no snap step).
