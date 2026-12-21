# TabPFN v2 as a prediction baseline (prediction only, no equation)
Code `fm_tabpfn.py`; data `results/fm_tabpfn_{classic,autofe,lin}.jsonl`; figure `figures/fm_tabpfn.png`. TabPFN v2 weights (not v2.5), CPU, `ignore_pretraining_limits`.
Extrapolation = train on the lower 70% of each input range, test on the upper 30% (`boxes()`); in-distribution = train and test in the lower 70%.

## Classic 40 equations (5% noise, N=300, seeds 0-2, 120 runs; median 11 s per fit+predict)
"ours" = macro formula from `classic_macro.jsonl` with its constants refit by least squares on the same noisy train-box data. The *structure* was chosen on full-box data, so the ours column is optimistic for extrapolation (the structure had seen the upper region).
| | in-dist NRMSE (median) | extrap NRMSE (median) | extrap R2 > 0.9 | extrap NRMSE < 0.1 |
|---|---|---|---|---|
| TabPFN v2 | 0.030 | 1.59 (median R2 -1.5) | 7.5% | 0% |
| ours, refit | 0.008 | 0.042 (median R2 0.998) | 88% | 68% |
TabPFN has lower extrapolation error than ours in 0/120 runs; in-distribution it is better in 2% of runs. Per-equation table: `python fm_tabpfn.py table classic`. TabPFN's in-distribution R2 is 0.98-1.00 everywhere (it fits the noise level), but it predicts roughly constant beyond the training box (trees-like behaviour); R2 is hugely negative where the target grows (Michaelis-Menten, Monod, Lineweaver-Burk: R2 down to -6000). Our worst extrapolations (NRMSE 0.4-0.7: Michaelis-Menten, Hill n=3, logistic, competitive inhibition, Lineweaver-Burk) are saturating forms where the wrong snapped structure/constants were extrapolated; TabPFN is still worse there.

### Unbiased rerun: macro pipeline on train-box data only (structure and constants selected there; same 120 runs, same split)
`results/fm_tabpfn_macro_train.jsonl` (`python fm_tabpfn.py macro_train`).
| | in-dist NRMSE | extrap NRMSE | extrap median R2 | extrap R2 > 0.9 | extrap NRMSE < 0.1 |
|---|---|---|---|---|---|
| TabPFN v2 | 0.030 | 1.59 | -1.54 | 8% | 0% |
| ours, train-box only | 0.010 | 0.058 | 0.997 | 83% | 64% |
| ours, structure from full box (above) | 0.008 | 0.042 | 0.998 | 88% | 68% |
TabPFN has lower extrapolation NRMSE than ours in 4/120 runs (3%). The selection bias was small (0.042 -> 0.058); the verdict is unchanged.

## autofe truths (p=5, N=1000, SNR 10, box [.5,3], 7 truths x 2 seeds; median 32 s)
In-distribution R2 >= 0.998 on all; extrapolation R2: gravity 0.78, lin+exp 0.86, lin+ln 0.91, lin+x3/x4 0.75, single-exp -0.50, linear -1.0, lin+x1x2 -3.7. Even the purely *linear* truth fails to extrapolate (R2 -1.0), which an OLS/GLM gets exactly. Rerun with ours = `autofe.fit` (the autofe pipeline on origin/main; `graph_eml.py` is not on origin/autofe, so not used), fit on the train box only, same data: median extrap NRMSE 0.015 (R2 >= 0.958 on all 14 runs, 1.0 on most) vs TabPFN 0.49 (R2 -7.4 .. 0.93); in-dist NRMSE 0.003 vs 0.018. Ours wins extrapolation on 14/14 (`results/fm_tabpfn_autofe.jsonl`, now includes the `*_ours` columns; TabPFN numbers re-drawn in that rerun, same seeds).

## bench_linreg, 5 regimes, seed 0, full N, test R2 vs the noisy test target (ceiling 0.990)
Times: 5 jobs in parallel on 4 CPU cores, 1 torch thread each (a lone p100 N=2000 fit took ~445 s with 2 threads). graph-linear numbers from origin/graph-linear `results/linreg_ours.jsonl` seed 0 (wall s there: 4 runs in parallel).
| regime | N | TabPFN R2 | TabPFN s | OLS R2 | graph-linear R2 | graph-linear s |
|---|---|---|---|---|---|---|
| p100 | 2000 | 0.990 | 790 | 0.990 | 0.990 | 0.3 |
| p100_int | 2000 | 0.989 | 793 | 0.844 | 0.990 | 0.4 |
| p250 | 2000 | 0.944 | 1549 | 0.989 | 0.991 | 1.4 |
| p500_n50 | 50 | 0.801 | 574 | - | 0.987 | 31.4 |
| p1000_n50_int | 50 | 0.176 | 544 | - | 0.108 | 22.0 |
Not run: other regimes and seeds 1-4 (scope cut by the owner; ~10 min per fit). p250 is not in `bench_linreg.REGIMES` (p=250, k=12, defined in `fm_tabpfn.REG`).

## Verdict
- In distribution TabPFN is an excellent predictor (R2 ~ noise ceiling) on low-dim equations and on p=100 linear data (with an interaction it even matches the truth, where OLS drops to 0.84), but it degrades with p (0.944 at p=250) and with p >> n (0.80 at p500_n50; 0.18 at p1000_n50_int, where graph-linear also fails, 0.11). It costs 10-1500 s per fit on CPU versus 0.2-30 s for graph-linear.
- Under extrapolation it is poor: median R2 -1.5 on the 40 classic equations, 0/120 runs better than our refit equations; it cannot extrapolate even a linear law. Our equations extrapolate (median R2 0.998) because the structure is the law; caveat above that the structure was selected with full-box data.
- It gives no equation, no coefficients, no uncertainty tied to a law. It is a good in-range predictor, not a replacement for the symbolic fit.
