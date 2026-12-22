# Predicting with the full posterior instead of the MAP (trial; not adopted)

Branch `predict-avg`, from graph-v2 7f6ec0d. One function, `post`, next to `pred` in `bench_unified.py`. No extra search: it uses the states already in `m.cache`.

## Arms (same fit)
- **MAP**: the single equation, as now.
- **ours, full posterior, mean**: weights exp(lp) over the states holding 99% of the mass, each with its own fitted constants, response scale.
- **ours, full posterior, median**: pointwise weighted median over the same states.

Noise families: the domain rule picks one family; the posterior is over that family's states only. Families are not mixed.
A state whose prediction is not finite at a point counts as +inf there, so the mean becomes non-finite and scores 1; nothing is guarded.

## Data and scoring
267 simulated runs (random 1000-1109, rand_classic 61000-61049, classic, autofe, odd, linreg seed 0) and the 28 development real datasets. 600 s per family fit, 6 GB.
Error = MAE / MAE of the training median, capped at 1, failed run = 1 for every arm (16 random draws: 8 timeouts, 8 out of memory). Simulated: against the noise-free truth. Real: against measured y.
Rows: `results/post_rows.jsonl`. Table: `python post_report.py results/post_rows.jsonl`.

## Result (capped mean; difference is arm - MAP, 90% bootstrap interval)

| data | n | col | MAP | posterior mean | posterior median | mean - MAP | median - MAP |
|---|---|---|---|---|---|---|---|
| simulated | 267 | in | 0.1842 | 0.2052 | 0.1834 | +0.0209 [+0.0078, +0.0363] | -0.0008 [-0.0017, -0.0000] |
| simulated | 267 | ex | 0.1967 | 0.2372 | 0.1955 | +0.0406 [+0.0209, +0.0619] | -0.0012 [-0.0028, +0.0003] |
| real | 28 | in | 0.5587 | 0.5659 | 0.5569 | +0.0073 [-0.0026, +0.0246] | -0.0018 [-0.0044, +0.0002] |
| real | 28 | ex | 0.6371 | 0.6522 | 0.6321 | +0.0151 [-0.0095, +0.0455] | -0.0050 [-0.0157, +0.0006] |

- **Mean: worse.** In 13 simulated runs and 1 real one, some state in the 99% set is non-finite at a test point. Without those runs the mean equals the MAP within noise (simulated in -0.0014 [-0.0036, +0.0011], ex +0.0001 [-0.0053, +0.0061]). On real extrapolation it is worse even when finite (red_wine 0.477 -> 0.774).
- **Median: equal to the MAP within noise.** Simulated: better in 21 runs, worse in 5 in-range; 9 / 3 in extrapolation; the summed gain is about 0.001. Real extrapolation: the whole -0.005 is one dataset (abalone 0.735 -> 0.587, MAP mass 0.10).
- States in the 99% set: median 12; one state in 23 of 279 fits.

## 90% predictive intervals (random draws, held-out noisy y)
| noise | n | mean coverage | median | runs below 0.8 |
|---|---|---|---|---|
| covered (normal, lognormal, Poisson) | 60 | 0.895 | 0.897 | 1 |
| not covered | 84 | 0.768 | 0.897 | 17 |
| real, in range | 28 | 0.896 | | |
| real, extrapolation | 28 | 0.741 | | |

The held-out noisy y on simulated data uses noise scales taken from the in-range truth. Intervals use a plug-in noise scale per state, no constant uncertainty.

## Decision
The MAP stays as the prediction: the mean is worse, the median is a tie, and the simpler one wins ties. The intervals are usable where the noise family is covered and in range; they are too narrow under uncovered noise and in extrapolation.
