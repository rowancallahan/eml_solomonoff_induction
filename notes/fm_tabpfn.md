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

## Odd-term extrapolation suite (`bench_odd.py`, `python fm_tabpfn.py odd 2`, `results/fm_tabpfn_odd.jsonl`)
p=10 inputs U(.5,3) (most are distractors), N=1000, 5% noise, 2 seeds, train on the lower 70% of every range, test on the upper 30%. Entries "a/b" are seeds 0/1.
Methods: TabPFN; **ours = graph_eml from origin/graph-model (fab39fe, `bench_unified.fit`; not graph-v2)**, structure and constants selected and refit on train data only (default budget: 40 sweeps x 3 chains, Gaussian vs lognormal by evidence); LassoCV (cv=5, standardized) on x_j plus all products x_i x_j (i<=j, 65 features).
Recovered = (ours) MAP structure refit to the noiseless train-box target within 1e-6 and no vanishing term (bench_unified.check); (lasso) selected support equals the true term set, only possible for the two truths expressible in the library (others counted as not recovered).
| truth | ext R2 TabPFN | ext R2 lasso(pairs) | ext R2 ours | ext NRMSE T / L / O | recovered lasso | recovered ours | s/run T / L / O |
|---|---|---|---|---|---|---|---|
| exp(.5x1)+x2x3 | -5.2/-6.3 | 0.992/0.995 | 0.990/0.987 | 2.60 / 0.08 / 0.108 | 0/2 | 0/2 | 102 / 0.04 / 18 |
| lin+1.5x1x2 | -5.3/-6.4 | 0.994/0.990 | 1.000/0.996 | 2.61 / 0.09 / 0.040 | 0/2 | 2/2 | 102 / 0.04 / 17 |
| x1/x2+x3 | 0.8/0.9 | 0.839/0.882 | 1.000/0.994 | 0.37 / 0.37 / 0.047 | 0/2 | 2/2 | 102 / 0.06 / 17 |
| lin+x1x2x3 | -13.7/-14.9 | 0.084/0.234 | 0.999/1.000 | 3.91 / 0.92 / 0.019 | 0/2 | 2/2 | 105 / 0.07 / 16 |
| x1^2*x2-x3 | -1.1/-1.5 | 0.582/0.534 | 1.000/1.000 | 1.52 / 0.66 / 0.005 | 0/2 | 2/2 | 97 / 0.05 / 8 |
| x1x2/x3^2 | -0.3/-0.1 | -0.063/-0.470 | 1.000/0.999 | 1.09 / 1.12 / 0.016 | 0/2 | 2/2 | 96 / 0.09 / 8 |
| ln(x1)*x2 | -2.3/-2.1 | 0.571/0.719 | 1.000/1.000 | 1.78 / 0.59 / 0.010 | 0/2 | 2/2 | 98 / 0.05 / 9 |
| 3lin+2inter | 0.7/0.7 | 0.990/0.995 | 0.828/0.968 | 0.52 / 0.08 / 0.297 | 0/2 | 0/2 | 98 / 0.04 / 8 |
- Ours: exact structure 12/16 and extrapolation R2 >= 0.99 on 5 of 8 truths. Misses: exp(.5 x1)+x2x3 (finds `x2 x3 + x1^2 + x1`, a polynomial stand-in, R2 0.99 but NRMSE 0.10-0.11 and would degrade further out; non-grid constant 0.5 inside exp) and 3lin+2inter (5 roots needed, kmax = 4 — likely cause, not tested; R2 0.83/0.97).
- Lasso with pairwise products is the right tool only when the truth lives in its library: it gets R2 0.99 on lin+1.5x1x2 and 3lin+2inter, but never recovers the exact support (non-zero spurious terms, ~16), and fails (R2 -0.5 .. 0.9) on ratio, ln, x1^2 x2, three-way and gravity truths.
- TabPFN: negative extrapolation R2 on 6/8 truths, best 0.86 on the ratio and 0.73 on 3lin+2inter. Seconds per run: TabPFN ~100, ours 7-18, lasso < 0.1 (4 procs in parallel, 1 thread each).

## graph v2 column (origin/graph-v2 fa6b1a6; `bench_unified.fit`, domain rule normal/lognormal, OMP_NUM_THREADS=1, fit on train box only)
`python fm_tabpfn.py odd_v2 2` / `classic_v2 3` -> `results/fm_tabpfn_{odd,classic}_v2.jsonl`. Same data, split and seeds as above. v1 = graph-model fab39fe.
**Odd-term suite** (seeds 0/1; recovery = structure check on noiseless train-box target):
| truth | ext R2 ours v1 | ext R2 ours v2 | ext NRMSE v1 / v2 | recovered v1 / v2 | s v1 / v2 |
|---|---|---|---|---|---|
| exp(.5x1)+x2x3 | 0.990/0.987 | 1.000/0.999 | 0.108 / 0.020 | 0/2 / 2/2 | 18 / 29 |
| lin+1.5x1x2 | 1.000/0.996 | 1.000/0.996 | 0.040 / 0.040 | 2/2 / 2/2 | 17 / 42 |
| x1/x2+x3 | 1.000/0.994 | 1.000/0.994 | 0.047 / 0.047 | 2/2 / 2/2 | 17 / 25 |
| lin+x1x2x3 | 0.999/1.000 | 0.522/0.365 | 0.019 / 0.744 | 2/2 / 0/2 | 16 / 155 |
| x1^2*x2-x3 | 1.000/1.000 | 0.980/1.000 | 0.005 / 0.072 | 2/2 / 1/2 | 8 / 119 |
| x1x2/x3^2 | 1.000/0.999 | 1.000/0.999 | 0.016 / 0.024 | 2/2 / 2/2 | 8 / 17 |
| ln(x1)*x2 | 1.000/1.000 | 0.286/1.000 | 0.010 / 0.431 | 2/2 / 1/2 | 9 / 23 |
| 3lin+2inter | 0.828/0.968 | 0.998/1.000 | 0.297 / 0.026 | 0/2 / 2/2 | 8 / 48 |
v2 recovers 12/16 (v1: 12/16) but different ones: v2 fixes exp(.5x1)+x2x3 (free constants: exp(c x1)) and 3lin+2inter (more roots), and loses lin+x1x2x3 (0/2: returns sum of pairwise products + extra terms, extrapolation R2 0.52 / 0.37), ln(x1)*x2 seed 0 and x1^2*x2-x3 seed 0 (wrong structures that fit in-range). Costs 17-155 s per run (v1 8-18 s).
**Classic extrapolation, 120 runs, train box only** (same split as the macro rerun):
| | in-dist NRMSE | extrap NRMSE | extrap median R2 | R2 > 0.9 | NRMSE < 0.1 |
|---|---|---|---|---|---|
| TabPFN v2 | 0.030 | 1.59 | -1.54 | 8% | 0% |
| macro (train box) | 0.010 | 0.058 | 0.997 | 83% | 64% |
| graph v2 | 0.011 | 0.074 | 0.994 | 81% | 62% |
v2 recovers the structure in 88/120 runs (median 19 s per run). It has lower extrapolation NRMSE than the macro pipeline in 43% of runs and than TabPFN in 95%. So v2 is about equal to the macro grammar on classic extrapolation (slightly worse), far ahead of TabPFN; on the odd-term suite it is better on non-grid constants and multi-root truths and worse on the three-way product and ln/x1^2 products.

## Real / paper datasets: TabPFN vs graph v2 (`python fm_tabpfn.py real`, `table_real`; `results/fm_tabpfn_real.jsonl`)
Data: origin/paper-benchmarks `data_papers.py` (only edit: `D` pointed to /tmp/pb/data/papers; srbench files fetched with its URLs). 20 Feynman sets = every 6th name of `srbench_names.txt` (includes feynman_test_5/12/18), subsampled to N=1000; all 14 Strogatz sets (N=400); diabetes, prostate. riboflavin (p=4088) **not run**. v2 = origin/graph-v2 fa6b1a6, `bench_unified.fit`, domain rule, fit on the training part only.
- **In-range**: random 80/20 split of the (sub)sample, test R2, **splits 0 and 1 for all 36 datasets (2 splits, not 5, as capped by the coordinator)**; median of the two. v2 peaks at ~13 GB RSS on p=4, N=1000 (the box has 15 GB), so v2 jobs ran one at a time (median 45 s per fit, up to 840 s; TabPFN 3 s, 1 GB).
- **Extrapolation** (truth sets only, 34): train N points sampled through the truth formula in the lower 70% of each input range (min/max of the dataset), test 2000 points in the upper 30%; noiseless. One run per dataset.
Winner = higher R2 by more than 0.01; ties otherwise.
| | datasets | TabPFN wins | tie | v2 wins | median R2 TabPFN / v2 |
|---|---|---|---|---|---|
| extrapolation, Feynman | 20 | 2 | 1 | 17 | 0.62 / 1.00 |
| extrapolation, Strogatz | 14 | 1 | 1 | 12 | -1.20 / 1.00 |
| in-range, Feynman | 20 | 3 | 12 | 5 | 0.999 / 1.000 |
| in-range, Strogatz | 14 | 2 | 6 | 6 | 0.996 / 1.000 |
| in-range, diabetes + prostate | 2 | 2 | 0 | 0 | 0.38 / 0.25 |
Per-dataset table: `python fm_tabpfn.py table_real`.
- Where TabPFN wins on extrapolation: feynman_I_6_2b (Gaussian pdf: v2 returns a wrong 8-term structure, R2 -34; TabPFN 0.95), feynman_test_18 and strogatz_bacres1 (v2 wrong / approximate, R2 -0.41 / 0.85 vs TabPFN 0.95 / 0.93); strogatz_predprey1 both fail (-0.74 v2, -2.8 TabPFN). v2 is also poor on feynman_II_35_21 (0.69; TabPFN 0.03) and feynman_III_10_19 (0.88; TabPFN -11.5).
- In-range both are at the noise-free ceiling on almost every truth set (13/20 and 9/14 ties). TabPFN is clearly ahead on diabetes (0.42 vs 0.34) and prostate (0.34 vs 0.15) (median of 2 splits; prostate has only 97 rows, so these are noisy): on real noisy data without a closed form TabPFN is the better predictor, as expected. v2 is ahead in-range on 11 truth sets, by the most where the formula is not smooth for the net (strogatz lv1 0.72 vs 1.00, lv2 0.60 vs 1.00, shearflow1 0.74 vs 1.00; Feynman III_15_27, III_7_38, II_4_23, I_30_3, I_39_22 by 2-3 points). TabPFN is ahead on 5 truth sets by 1-6 points (feynman_I_6_2b, I_44_4, II_15_5; strogatz barmag1, shearflow2).
- Cost: v2 is 15x slower than TabPFN in range (45 s vs 3 s median) and needs up to 13 GB of memory.
- Verdict: on datasets with a closed form, v2 extrapolates where TabPFN cannot (29/34 wins), but it is not a uniformly better predictor: 4/34 extrapolation losses from wrong structure, and on real data without a closed form TabPFN wins. Only 2 in-range splits and 1 extrapolation run per dataset; riboflavin not run.
