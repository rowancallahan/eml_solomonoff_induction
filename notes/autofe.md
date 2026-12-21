# autofe: all-linear + <= 2 special EML terms

Code: `autofe.py`; bench `bench_autofe.py` (800 runs = 10 truths x p {5,10} x N {200,1000} x SNR {10,2} x 10 seeds); raw rows `results/autofe_*.jsonl`;
figure `figures/autofe.png`. Baselines: OLS, LassoCV and pysindy STLSQ on a brute-force library (linear, pair products/ratios, squares, exp(±x), ln x), oracle GLM with the true features.
"exact" = MAP feature set (and snapped rational constants) equals the truth. LassoCV/STLSQ exact is ~0 by construction: they never return a sparse set of 3-6 features out of ~150 library columns.

## exp(c·x) bug: verdict
The current code has no exp bug (`python bench_autofe.py check` asserts it): on clean cases (single-exp SNR 1000, lin+exp SNR 100 and 1000) the true special with the true
rate (c = 0.800 / -0.698 / -0.697 vs 0.8 / -0.7) is the top-evidence special set, 5.7-6.6 nats ahead of the runner-up. The interim 4/80 came from the earlier code.
The remaining misses are not search or Laplace bugs; they are low-information cases (truth_gap = best-model lp minus best true-structure lp, always finite for single-exp):
- single-exp (31%): all 55 misses return the log-link model `exp(a + b·x1)` (gap 5-7 nats). 1 + 2·exp(0.8x) on x in [0.5, 3] is almost exp(0.97 + 0.72x); the exp special costs ~8 bits + a free rate, and at SNR 2 (or N=200) the data cannot pay for it. Exact at N=1000, SNR 10 (1.0), 0 at SNR 2.
- lin+exp (5%): exp(-0.7·x5) on [0.5, 3] is within noise of `ln x5` (+ x5): at SNR 10, RSS 20.63 (truth) vs 20.71 (ln x5), a 2-nat gap. At SNR >= 100 it is found every time. 15/80 runs never scored the true set (search miss, gap inf), the rest are gaps of 1-10 nats.
- Fix would be a prior/search change (cheaper exp, or a snapped rate), not a bug fix; not done.

## Results (80 runs per truth)
| truth | ours: exact / special ok | lasso: exact / special ok | stlsq: exact / special ok | ols: exact / special ok | ours false special | n |
|---|---|---|---|---|---|---|
| linear | 0.91 / 1.00 | 0.00 / 0.00 | 0.09 / 0.09 | 0.82 / 1.00 | 0.00 | 80 |
| lin+x1x2 | 0.79 / 0.90 | 0.00 / 0.00 | 0.00 / 0.01 | 0.00 / 0.00 | 0.07 | 80 |
| lin+x3/x4 | 0.93 / 1.00 | 0.00 / 0.00 | 0.03 / 0.03 | 0.00 / 0.00 | 0.00 | 80 |
| lin+exp | 0.05 / 0.09 | 0.00 / 0.00 | 0.01 / 0.01 | 0.00 / 0.00 | 0.47 | 80 |
| lin+ln | 0.81 / 0.89 | 0.00 / 0.00 | 0.07 / 0.07 | 0.00 / 0.00 | 0.03 | 80 |
| single-exp | 0.31 / 0.31 | 0.00 / 0.00 | 0.04 / 0.05 | 0.00 / 0.00 | 0.69 | 80 |
| poisson-size | 0.90 / 0.96 | 0.00 / 0.00 | 0.00 / 0.04 | 0.00 / 0.00 | 0.04 | 80 |
| gravity | 0.88 / 0.97 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.03 | 80 |
| control | 0.93 / 1.00 | 0.00 / 0.00 | 0.30 / 0.30 | 0.85 / 1.00 | 0.00 | 80 |
| single-exp-sat | 0.66 / 0.66 | 0.03 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 | 0.34 | 80 |

ours exact recovery by (p, N, SNR):
| truth | p5 N200 s10 | p5 N200 s2 | p5 N1000 s10 | p5 N1000 s2 | p10 N200 s10 | p10 N200 s2 | p10 N1000 s10 | p10 N1000 s2 |
|---|---|---|---|---|---|---|---|---|
| linear | 0.9 | 0.9 | 0.9 | 1.0 | 0.8 | 1.0 | 1.0 | 0.8 |
| lin+x1x2 | 0.9 | 0.4 | 1.0 | 1.0 | 0.9 | 0.2 | 1.0 | 0.9 |
| lin+x3/x4 | 0.8 | 0.8 | 1.0 | 1.0 | 0.9 | 0.9 | 1.0 | 1.0 |
| lin+exp | 0.0 | 0.0 | 0.3 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 |
| lin+ln | 0.9 | 0.5 | 1.0 | 0.8 | 0.9 | 0.4 | 1.0 | 1.0 |
| single-exp | 0.2 | 0.0 | 1.0 | 0.0 | 0.3 | 0.0 | 1.0 | 0.0 |
| poisson-size | 0.9 | 0.8 | 1.0 | 1.0 | 0.8 | 0.7 | 1.0 | 1.0 |
| gravity | 1.0 | 0.6 | 1.0 | 0.8 | 1.0 | 0.7 | 1.0 | 0.9 |
| control | 0.8 | 1.0 | 0.9 | 1.0 | 0.9 | 0.9 | 1.0 | 0.9 |
| single-exp-sat | 0.9 | 0.3 | 1.0 | 0.6 | 0.7 | 0.3 | 1.0 | 0.5 |

| truth | coef RMSE median: ours / oracle / lasso / stlsq / ols | 90% coverage: ours (exact runs) / oracle | held-out R² median: ours / oracle / lasso / stlsq / ols | Poisson dev: ours / oracle / lasso | s/run: ours / lasso / stlsq |
|---|---|---|---|---|---|
| linear | 0.0193 / 0.0193 / 0.472 / 0.838 / 0.0183 | 0.85 / 0.86 | 0.9995 / 0.9995 / 0.9965 / 0.9941 / 0.9992 | – | 1.64 / 0.13 / 0.26 |
| lin+x1x2 | 0.0597 / 0.0561 / 0.67 / 1.18 / 1.49 | 0.87 / 0.87 | 0.9994 / 0.9995 / 0.9964 / 0.9897 / 0.9373 | – | 4.33 / 0.10 / 0.21 |
| lin+x3/x4 | 0.0334 / 0.0334 / 0.632 / 1.08 / 1.22 | 0.91 / 0.92 | 0.9994 / 0.9994 / 0.9958 / 0.9909 / 0.8612 | – | 4.89 / 0.13 / 0.23 |
| lin+exp | 0.891 / 0.0761 / 0.979 / 1.31 / 0.937 | 0.67 / 0.89 | 0.9988 / 0.9994 / 0.9961 / 0.9924 / 0.9959 | – | 3.91 / 0.12 / 0.20 |
| lin+ln | 0.0438 / 0.0401 / 1.05 / 1.36 / 1 | 0.90 / 0.89 | 0.9994 / 0.9994 / 0.9958 / 0.9933 / 0.9810 | – | 3.14 / 0.17 / 0.21 |
| single-exp | 2 / 0.0131 / 1.37 / 1.4 / 2 | 0.04 / 0.93 | 0.9994 / 0.9999 / 0.9993 / 0.9984 / 0.9362 | – | 4.22 / 0.05 / 0.20 |
| poisson-size | 0.0126 / 0.014 / 0.254 / 0.849 / 0.459 | 0.94 / 0.92 | 0.9990 / 0.9988 / 0.9842 / 0.9404 / 0.2734 | 1.06 / 1.06 / 1.2 | 4.38 / 0.09 / 0.23 |
| gravity | 0 / 0.0218 / 1.41 / 1.68 / 1.41 | 1.00 / 0.91 | 1.0000 / 0.9997 / 0.9443 / 0.9675 / 0.8501 | – | 3.82 / 0.35 / 0.21 |
| control | 0.0234 / 0.0234 / 0.365 / 0.554 / 0.0259 | 0.89 / 0.89 | 0.9995 / 0.9996 / 0.9952 / 0.9866 / 0.9991 | – | 3.08 / 0.11 / 0.24 |
| single-exp-sat | 0.107 / 0.0318 / 0.507 / 2 / 4 | 0.47 / 0.90 | 0.9996 / 0.9998 / 0.9972 / 0.9987 / 0.8715 | – | 4.24 / 0.06 / 0.20 |

false special term in MAP (linear + control, 160 runs): ours 0.000, lasso 1.000, stlsq 0.806; ours max PIP of any false special: median 0.001, 90th pct 0.005; lasso median nnz 22

## Plain verdict
- Linear-family truths (linear, control, +x1·x2, +x3/x4, +ln x2, poisson size offset, gravity): autofe recovers the exact structure 79-93% of the time, coefficient RMSE equal to the oracle GLM's, 90% intervals cover ~0.85-0.94, held-out R² equal to oracle. LassoCV and STLSQ never recover the structure and are 10-40x worse on coefficient RMSE; they add ~22 spurious library terms (median).
- OLS equals autofe on pure-linear data (0.82 vs 0.91 exact; coefficient RMSE the same) and cannot represent anything else.
- False positives: on linear + control (160 runs) autofe puts a false special term in the MAP 0/160 times (max false-special PIP median 0.001, 90th pct 0.005); LassoCV 160/160, STLSQ 81%. In the other truths false specials are 0-7%, except where an exp truth is mimicked (below).
- Weak spot: exponentials. single-exp 31%, lin+exp 5%, single-exp-sat 66% exact (false special 69%, 47%, 34%). Misses are the near-equivalent alternatives above, so coefficients for these truths are wrong (single-exp coefficient RMSE median 2 = the whole term missed, vs 0.013 oracle), although held-out R² stays within 0.001-0.01 of oracle.
- Cost: 1.6-4.9 s/run vs 0.05-0.35 s for the baselines.

## Follow-up: cheaper exp prior (coordinator request)
- (a) Snapped rational rate: not run. The true rates 0.8 = 4/5 and -0.7 = -7/10 cost 10-14 bits as rationals (`rat_bits`), more than the continuous rate's 1 + 1/2 log2 N ≈ 6 bits, so snapping cannot help these truths.
- (b) `EXP_DISC` (bits subtracted from every exp special's price; default 0 = unchanged). Exp's depth is already 1, so re-pricing by depth gives nothing; a flat discount is what was tested.
  Subset only (p=5; (N=1000, SNR 2) and (N=200, SNR 10); 10 seeds each = 20 runs per cell), exact / false special:

| EXP_DISC | single-exp | lin+exp | control |
|---|---|---|---|
| 0 | 0.10 / 0.00 | 0.00 / 0.70 | 0.90 / 0.00 |
| 3 | 0.30 / 0.00 | 0.05 / 0.35 | 0.90 / 0.00 |
| 6 | 0.35 / 0.05 | 0.35 / 0.00 | 0.90 / 0.00 |

  A 6-bit discount helps on the hard subset and keeps control at 0 false specials. Not adopted as default: this is a prior tuned on the benchmark's own exp truths, single-exp-sat, p=10 and the full 80-run grids were not rerun, and a discount of this size means a free-rate exp costs about as much as `ln x`. Needs a full rerun (all 10 truths) before changing the default.

## Search misses (17 runs where the true set was never scored) and graph-v2 harness
Cause: the screen ranks every (S, rate-grid) candidate with the full block and evaluates only the top T=20; at low SNR / N=200 / p=10 the true exp(c·x_j) sits at rank 37-49
(grid rates -0.5, -1 vs true -0.7 are too coarse to separate it from noise), so it is never rate-refined or block-enumerated. Not a prior or Laplace issue.
Fix (`autofe.py`, `strat`): also evaluate the best-screened grid rate of every exp variable (<= p extra S; `evaluate` refines the rate). As an MCMC proposal this is an
independence proposal q(S) = 1/2 softmax(screen score) + 1/2 uniform over variables' best-screened exp singletons; the mixture density is evaluated in the MH ratio,
so the ratio stays exact (same screen-as-mixture structure graph-v2 already uses).
Before / after (full 80 runs): true set never scored 17 -> 0 (lin+exp 15 -> 0, single-exp-sat 2 -> 0); exact lin+exp 0.05 -> 0.05, single-exp 0.31 -> 0.31, single-exp-sat 0.66 -> 0.68;
false special 0.475 / 0.69 / 0.34 -> 0.475 / 0.69 / 0.33; control exact 0.93, false special 0.00 unchanged; median s/run 6.2 / 7.4 / 7.6 vs 3.9 / 4.2 / 4.2 (control 3.1 -> 3.9).
So the misses were real but not what limits exp recovery: those runs lose to a near-equivalent model (see above), now scored with a finite gap.
graph-v2 check: origin/graph-v2 only ran 21 autofe rows on its own older simulator (results/unified_autofe.jsonl, p=5, N=1000, SNR 10), so it cannot be compared on these 17;
the harness below can run it on them.
`v2_autofe.py`: runs graph-v2 (`V2_DIR` = checkout of the stable commit) on this simulator and the same 800-run grid, rows to results/v2_autofe800.jsonl (key `v2`); smoke-tested on one row.

## graph-v2 (fa6b1a6) on the same 800 runs — `results/v2_autofe800.jsonl`
Same simulator and grid (10 truths x p {5,10} x N {200,1000} x SNR {10,2} x 10 seeds); v2 run via `v2_autofe.py` (4 shards, 1 thread each, Normal noise, Poisson for poisson-size).
Criteria differ: v2 "exact" = MAP structure refits the noiseless test mean to 1e-6 (bench_unified.check); autofe "exact" = MAP feature-key set (and snapped constants) equals the truth. Held-out R² is vs the noiseless mean for both.

| truth | v2 exact | autofe exact | held-out R² median v2 / autofe | s/run median v2 / autofe |
|---|---|---|---|---|
| linear | 0.99 | 0.91 | 0.9995 / 0.9995 | 9 / 1.6 |
| lin+x1x2 | 0.71 | 0.79 | 0.9995 / 0.9994 | 12 / 4.3 |
| lin+x3/x4 | 0.85 | 0.93 | 0.9994 / 0.9994 | 13 / 4.9 |
| lin+exp | 0.00 | 0.05 | 0.9989 / 0.9988 | 11 / 6.2 |
| lin+ln | 0.69 | 0.81 | 0.9990 / 0.9994 | 11 / 3.1 |
| single-exp | 0.29 | 0.31 | 0.9994 / 0.9994 | 7 / 7.4 |
| poisson-size | 0.93 | 0.90 | 0.9988 / 0.9990 | 14 / 4.4 |
| gravity | 0.79 | 0.88 | 0.9998 / 1.0000 | 9 / 3.8 |
| control | 0.99 | 0.93 | 0.9996 / 0.9995 | 8 / 3.9 |
| single-exp-sat | 0.61 | 0.68 | 0.9996 / 0.9996 | 6 / 7.6 |
| all (800) | 0.68 | 0.72 | | |

Verdict: graph-v2 matches or slightly beats autofe only on the plain-linear truths (linear 0.99 vs 0.91, control 0.99 vs 0.93, poisson-size 0.93 vs 0.90); autofe is ahead by 2-14 points on the five truths with an engineered term
(x1·x2, x3/x4, ln, gravity, sat-exp) and both fail on exp (lin+exp 0.00 vs 0.05, single-exp 0.29 vs 0.31), for the same near-equivalence reason. Predictive R² is the same, so the differences are in structure choice, not fit. v2 is 1.5-6x slower.
No old-graph-model run exists on this grid (only 21 rows on an older simulator, results/unified_autofe.jsonl), so that comparison was not made. v2 false-special rates were not scored (no feature-key mapping).
