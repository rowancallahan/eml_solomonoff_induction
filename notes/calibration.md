# Calibration of error bars (success criterion 3)

Code: `calibration.py` (`const`, `linear`, `struct`, `nuts`, `fix`, `report`). Data: `results/calib_*.jsonl`. Figure: `figures/calibration.png`.
Model files are imported unedited from `origin/graph-model` (c14fe4e: `graph_eml.py`, `bench_unified.py`) and `origin/graph-linear` (7f81205: `linreg_mcmc.py`,
`bench_linreg.py`); they are not committed here. graph-model's rewrite had not been pushed when these runs were made, so everything below measures the
fixed g = N collapsed output layer (`Graph.lev`). Re-run `python calibration.py const linear struct report` after the rewrite lands.

![calibration](../figures/calibration.png)

## Verdict

**Not calibrated as the model stands. One cause, one cheap fix, and with the fix the fixed-structure error bars are calibrated.**

1. **Constants, fixed structure** (22 classic equations, 17 inner constants, 46 coefficients, 200 datasets x 2 noise levels; nominal 90 / 95):
   - The model's own posterior (g = N, exact samples): **0.985 / 0.995 at 1% noise** (intervals 2.9x too wide), 0.92 / 0.96 at 5%.
   - The intervals actually printed by `bench_unified.sanity` and `linreg_mcmc` (g/(1+g) x OLS with the OLS sd): **0.43 / 0.51 at 1% noise**, 0.85 / 0.92 at 5%.
     Some equations are at 0.00 (gravity, oscillator). In the existing sanity runs (noise sd 1, N = 200) the same intervals cover 0.89 (270 coefficients): the defect only shows at high signal-to-noise.
   - Reference posterior (g -> infinity, exact samples): **0.895 / 0.945 (coefficients), 0.886 / 0.941 (inner constants) at 1%; 0.903 / 0.948 and 0.893 / 0.947 at 5%.** Width / sampling-sd width = 0.99-1.00.
   - Old Laplace (Gauss-Newton, plug-in sigma): 0.896 / 0.947 and 0.885 / 0.943. The earlier "Laplace 0.91" is confirmed.
   - Earlier "NUTS 0.99, too wide" is **not reproduced**: the same NUTS model and priors give 0.87-0.95 per equation (mean 0.905) over 50 datasets each (table 6). The old figure came from 157 parameters on at most 6 datasets per equation.
2. **Predictions, fixed structure**: reference posterior 0.899 / 0.949 in the box and 0.897 / 0.947 extrapolated, at the oracle width (1.00-1.02). g = N: 0.996 at 1% noise, 2.8x too wide.
   GP baseline: 0.90 in the box at the same width, but 0.82-0.85 extrapolated with intervals 3.6-12x wider. Bootstrap linear OLS: 0.89 in the box at 3-14x the width, 0.28-0.30 extrapolated. We beat both baselines given the right structure.
3. **Structure uncertainty** (new: 359 full graph-model runs, 6 targets, 30 datasets x 2 noise levels):
   - Prediction intervals for y*: MAP structure 0.907 in / 0.886 extrapolated; structure-averaged (top 6 graphs) 0.908 / 0.906.
   - For the noiseless f: MAP 0.874 / 0.845, structure-averaged 0.913 / 0.914. When the MAP structure is wrong (43 runs) MAP covers f at 0.62 / 0.41 and the average at 0.82 / 0.78.
     Ignoring structure uncertainty costs 3-7 points of coverage for f overall; averaging removes it on these targets.
   - Sparse linear, strong signal (p = 100 / 500 / 1000): everything is calibrated (coefficients 0.88-0.90, predictions 0.89-0.91), intervals 1.0x oracle against 1.03-1.42x for full OLS. We beat OLS on width at equal coverage.
   - Sparse linear, weak signal (N = 200, |beta| 0.1-0.5, sd 1): **we lose to full OLS on coverage.** Non-zero coefficients: 0.52 (selected support), 0.63 (averaged); f: 0.55 / 0.75; y* under 3x extrapolation 0.81 / 0.86. OLS: 0.90 everywhere at 1.44x the width.
4. **Structure probability** (table 4): not calibrated, and the direction depends on the suite.
   - New runs are under-confident below 0.8 (reported 0.35 -> recovered 0.61; 0.63 -> 0.91) and right above 0.95 (0.98 -> 1.00). "Recovered" counts any structure whose refit equals the true function, so several keys share the truth and the top key's mass understates it.
   - graph-model's existing classic suite is over-confident: reported 0.98 -> recovered 0.72 (57 runs), 0.63 -> 0.39. These are search or family failures with a confident wrong mode; the mass is normalised over visited graphs only.
   - Linear MCMC modal support: 0.27 -> 0.44, 0.65 -> 0.64, 0.87 -> 0.94, 0.99 -> 1.00. Reasonable.

## Diagnosis

| suspect | finding | evidence |
|---|---|---|
| **the g parameter (fixed g = N)** | **the cause.** The posterior mean is g/(1+g) x OLS: a relative bias of 1/(N+1), which is t/(N+1) standard errors (t = the coefficient's t-statistic). The posterior scale uses yy - g/(1+g) R = SSE + R/(N+1): sigma^2 is inflated by 1 + R / ((N+1) SSE). Both terms matter once R^2 > 1 - 1/N, i.e. noise below about 5% at N = 300. | table 7: coverage of the printed intervals falls 0.90 -> 0.84 -> 0.27 -> 0.02 as noise goes 20% -> 5% -> 1% -> 0.2%; the exact g = N posterior goes 0.90 -> 0.91 -> 0.97 -> 1.00 with width 1.0x -> 1.2x -> 3.1x -> 14x |
| sigma treatment | not a problem at N = 300 (plug-in normal 0.893-0.910, same as t). Plug-in under-covers for N <= 20 (0.85 at N = 10, 0.88 at N = 20); t quantiles fix it. The sigma problem that matters is the g = N inflation above. | table 7, second block |
| Laplace in skewed / nonlinear constants | small. Worst rows: Stefan-Boltzmann exponent and logistic at 1% (0.83-0.86), Haldane at 5% (0.87). Exact sampling does not improve them (0.83-0.88), so it is not the Gaussian approximation (se 0.02 per row; close to what the minimum over 44 conditions gives by chance); one-sided misses are at most 0.085 vs 0.05 nominal. | table 1, third block |
| ignoring structure uncertainty | real when the structure is in doubt: 3-7 points for f after graph search, 20-40 points in the weak sparse regime. In the weak regime the driver is again g = N (Lindley penalty on small effects) plus the sparse support prior. | tables 3, 5 |
| NUTS priors | not a problem (table 6). | |

## Fix, with numeric checks

1. **Output layer: replace fixed g = N by a prior on g (Zellner-Siow, g ~ InvGamma(1/2, N/2)), or at least report constants and predictions from the g -> infinity conditional posterior.**
   Zellner-Siow is proper, so the structure evidence stays defined; it costs a 1-D quadrature per evidence call. Check (10 structures x 200 datasets, table 7): coverage 0.89-0.91 / 0.95-0.96 at every noise level from 0.2% to 50% and every N from 10 to 300, width 1.00-1.08x the reference. g -> infinity: 0.89-0.91 / 0.95-0.96, and on all 22 equations 0.895 / 0.945 (table 1).
2. **Report structure-averaged intervals, not MAP-conditional ones.** Check: f coverage 0.874 -> 0.913 in the box, 0.845 -> 0.914 extrapolated (table 5), width unchanged (1.00-1.05x oracle).
3. **Weak sparse regime: adaptive g and a non-sparse support prior.** Check with local empirical-Bayes g + BB(1,1) (table 3, last block): f coverage 0.75 -> 0.92 in distribution and 0.72 -> 0.92 extrapolated; y* extrapolated 0.86 -> 0.91; width 1.05x oracle against OLS 1.44x.
   Not fixed: non-zero coefficient coverage is still 0.73-0.78 (OLS 0.90), and inclusion probabilities become over-confident (0.6-0.7 bin -> 0.46 true). A point mass at zero cannot cover a small non-zero effect.
4. Structure probability: no fix tested. Two things to try in graph-model: merge function-equivalent keys before reporting mass, and do not report mass when chains disagree (Hill: chains agree 0.43-0.46).

## Needed changes outside this branch (not made; branch rule)
- `graph_eml.Graph.lev`: mix over g (Zellner-Siow or hyper-g/n) instead of g = N. This also changes the structure evidence at high signal-to-noise, where the R/(N+1) term currently dominates SSE.
- `bench_unified.sanity`, `linreg_mcmc.one`: the reported `coef` / `sd` (g/(1+g) x OLS, OLS sd) are neither the model posterior nor calibrated at high SNR; report OLS-centred or Zellner-Siow intervals.

## Limits
- Constants are tested at the true structure with NLS started at the truth. Structure-averaged intervals for constants exist only for the linear regimes (a constant has no meaning across different graphs); for graphs, averaging is tested on predictions.
- Data are simulated with the model's own noise term (Normal on y, or Normal on ln y for the three lognormal cases). Misspecified noise is not tested.
- Structure-search runs: 6 easy-to-medium targets, Normal noise only, old graph-model version, 30 datasets per cell (stopped early from 50; one cell has 29). Per-cell f coverage has se 0.06.
- Extrapolation = all inputs beyond the box by up to half its width (classic), or 3x the test inputs (linear). Further out was not tested.
- GP baseline: one ARD RBF + white kernel, no restarts (lbfgs convergence warnings on some datasets). Baselines use the first 100 datasets per case.
- "MCMC" for fixed structures = independence Metropolis-Hastings on the collapsed posterior of the inner constants (acceptance > 0.1 asserted), then exact conditional draws of sigma, b, a.

# Tables (output of `python calibration.py report`)

Methods: `laplace` old pipeline; `coded` printed intervals (g/(1+g) OLS, OLS sd); `gN_lap` / `gN_mcmc` the model's g = N posterior by Laplace / exact samples; `ref_mcmc` g -> infinity, exact samples;
`sel_*` conditional on the median-probability support; `bma_*` averaged over sampled supports; `map_*` / `bma_ref` MAP graph / top-6 graphs; `zs` Zellner-Siow; `plug` plug-in sigma with normal quantiles.

## 1. Constants, fixed structure (22 equations x 200 datasets per noise level; mean coverage over parameters)

| method (90% / 95% coverage; (n parameters; interval width / sampling-sd width)) | coefficients a, b @ 1% | inner constants th @ 1% | coefficients a, b @ 5% | inner constants th @ 5% |
|---|---|---|---|---|
| laplace | 0.896 / 0.947 (46; w 0.99) | 0.885 / 0.943 (17; w 0.99) | 0.902 / 0.950 (46; w 1.00) | 0.895 / 0.952 (17; w 0.99) |
| coded | 0.428 / 0.505 (24; w 0.99) | - | 0.848 / 0.915 (24; w 0.99) | - |
| gN_lap | 0.985 / 0.996 (46; w 2.89) | 0.999 / 1.000 (17; w 2.52) | 0.923 / 0.961 (46; w 1.15) | 0.942 / 0.977 (17; w 1.13) |
| gN_mcmc | 0.985 / 0.995 (46; w 2.87) | 0.999 / 1.000 (17; w 2.52) | 0.922 / 0.962 (46; w 1.15) | 0.936 / 0.973 (17; w 1.13) |
| ref_mcmc | 0.895 / 0.945 (46; w 0.99) | 0.886 / 0.941 (17; w 0.99) | 0.903 / 0.948 (46; w 1.00) | 0.893 / 0.947 (17; w 0.99) |

| equation (90% coverage, all constants) | laplace 1% | coded 1% | gN_mcmc 1% | ref_mcmc 1% | laplace 5% | coded 5% | gN_mcmc 5% | ref_mcmc 5% |
|---|---|---|---|---|---|---|---|---|
| kinetic m v^2/2 | 0.905 | 0.005 | 0.988 | 0.895 | 0.910 | 0.810 | 0.927 | 0.910 |
| potential m g h | 0.893 | 0.080 | 0.982 | 0.893 | 0.885 | 0.800 | 0.890 | 0.890 |
| sin x | 0.923 | 0.475 | 0.955 | 0.915 | 0.933 | 0.910 | 0.923 | 0.930 |
| pendulum 2pi sqrt(L/g) | 0.890 | 0.595 | 0.938 | 0.885 | 0.913 | 0.915 | 0.927 | 0.913 |
| x^2 + y^2 | 0.902 | 0.448 | 0.992 | 0.902 | 0.890 | 0.863 | 0.913 | 0.892 |
| Lineweaver-Burk 0.25/S + 0.5 | 0.897 | 0.250 | 0.972 | 0.905 | 0.925 | 0.915 | 0.935 | 0.925 |
| Henderson-Hasselbalch | 0.900 | 0.835 | 0.930 | 0.900 | 0.915 | 0.900 | 0.927 | 0.915 |
| gravity (lognormal) | 0.885 | 0.000 | 1.000 | 0.893 | 0.897 | 0.735 | 0.917 | 0.900 |
| allometric 3.4 M^0.75 (lognormal) | 0.897 | 0.035 | 0.992 | 0.903 | 0.917 | 0.765 | 0.923 | 0.910 |
| Q10 (lognormal) | 0.890 | 0.010 | 1.000 | 0.883 | 0.897 | 0.750 | 0.897 | 0.895 |
| Michaelis-Menten 2 S/(0.5 + S) | 0.897 | 0.790 | 0.975 | 0.900 | 0.897 | 0.905 | 0.907 | 0.892 |
| Hill n=2 1.5 S^2/(1 + S^2) | 0.912 | 0.345 | 0.988 | 0.912 | 0.875 | 0.860 | 0.885 | 0.882 |
| Monod 0.8 S/(2 + S) | 0.903 | 0.585 | 0.983 | 0.910 | 0.912 | 0.890 | 0.923 | 0.915 |
| Arrhenius 5 exp(-4/T) | 0.907 | 0.640 | 1.000 | 0.902 | 0.910 | 0.870 | 0.940 | 0.915 |
| Gompertz 5 exp(-3 exp(-0.5 t)) | 0.901 | 0.785 | 0.998 | 0.903 | 0.903 | 0.910 | 0.930 | 0.908 |
| logistic 10/(1 + 9 exp(-0.8 t)) | 0.856 | 0.825 | 1.000 | 0.859 | 0.895 | 0.860 | 0.896 | 0.883 |
| oscillator A cos(1.5 t) | 0.893 | 0.000 | 1.000 | 0.892 | 0.897 | 0.735 | 0.965 | 0.898 |
| damped exp(-0.3 t) cos(2 t) | 0.897 | 0.005 | 1.000 | 0.901 | 0.898 | 0.770 | 0.979 | 0.905 |
| Bateman 5(exp(-0.2 t) - exp(-1.5 t)) | 0.899 | 0.710 | 1.000 | 0.901 | 0.894 | 0.887 | 0.944 | 0.897 |
| Gaussian exp(-x^2/2) | 0.883 | 0.035 | 0.998 | 0.885 | 0.908 | 0.780 | 0.938 | 0.902 |
| Stefan-Boltzmann 5.67 A T^4 | 0.845 | 0.780 | 1.000 | 0.838 | 0.915 | 0.910 | 0.975 | 0.912 |
| Haldane 2 S/(0.5 + S + S^2/3) | 0.886 | 0.880 | 0.994 | 0.879 | 0.869 | 0.855 | 0.875 | 0.869 |

| inner constants with the most one-sided Laplace misses | noise | laplace c90 | missed below / above | ref_mcmc c90 |
|---|---|---|---|---|
| Arrhenius 5 exp(-4/T): th1 | 0.01 | 0.900 | 0.075 / 0.025 | 0.900 |
| Haldane 2 S/(0.5 + S + S^2/3): th1 | 0.05 | 0.875 | 0.040 / 0.085 | 0.865 |
| Haldane 2 S/(0.5 + S + S^2/3): th2 | 0.05 | 0.875 | 0.040 / 0.085 | 0.860 |
| Gompertz 5 exp(-3 exp(-0.5 t)): th2 | 0.05 | 0.885 | 0.035 / 0.080 | 0.895 |
| oscillator A cos(1.5 t): th1 | 0.05 | 0.895 | 0.035 / 0.070 | 0.895 |
| logistic 10/(1 + 9 exp(-0.8 t)): th2 | 0.05 | 0.880 | 0.045 / 0.075 | 0.870 |

## 2. Predictions, fixed structure (20 held-out points per dataset; extrap = every input beyond the box by up to half its width)

| method (new observation y*; w = median 90% width / oracle width 2 x 1.645 sigma) | in @ 1% | extrap @ 1% | in @ 5% | extrap @ 5% |
|---|---|---|---|---|
| laplace | 0.899 / 0.949 (w 1.01) | 0.898 / 0.948 (w 1.01) | 0.899 / 0.949 (w 0.99) | 0.899 / 0.949 (w 1.00) |
| gN_lap | 0.996 / 0.998 (w 2.82) | 0.996 / 0.998 (w 2.92) | 0.942 / 0.975 (w 1.13) | 0.940 / 0.974 (w 1.16) |
| gN_mcmc | 0.996 / 0.998 (w 2.82) | 0.995 / 0.998 (w 2.91) | 0.941 / 0.974 (w 1.13) | 0.939 / 0.973 (w 1.16) |
| ref_mcmc | 0.899 / 0.949 (w 1.01) | 0.897 / 0.947 (w 1.02) | 0.899 / 0.949 (w 1.00) | 0.899 / 0.948 (w 1.00) |
| gp | 0.897 / 0.947 (w 1.02) | 0.853 / 0.892 (w 11.92) | 0.900 / 0.948 (w 1.01) | 0.818 / 0.862 (w 3.56) |
| bootols | 0.890 / 0.938 (w 13.89) | 0.279 / 0.372 (w 14.19) | 0.888 / 0.938 (w 2.94) | 0.303 / 0.390 (w 2.98) |

| method (noiseless f(x*); w in units of the oracle noise width) | in @ 1% | extrap @ 1% | in @ 5% | extrap @ 5% |
|---|---|---|---|---|
| laplace | 0.896 / 0.948 (w 0.09) | 0.892 / 0.945 (w 0.16) | 0.899 / 0.949 (w 0.08) | 0.901 / 0.946 (w 0.15) |
| gN_lap | 0.993 / 0.998 (w 0.27) | 0.991 / 0.998 (w 0.42) | 0.932 / 0.968 (w 0.09) | 0.925 / 0.963 (w 0.18) |
| gN_mcmc | 0.992 / 0.998 (w 0.27) | 0.990 / 0.998 (w 0.43) | 0.930 / 0.967 (w 0.09) | 0.922 / 0.962 (w 0.18) |
| ref_mcmc | 0.896 / 0.947 (w 0.09) | 0.893 / 0.945 (w 0.15) | 0.899 / 0.949 (w 0.08) | 0.898 / 0.945 (w 0.15) |
| gp | 0.854 / 0.914 (w 0.17) | 0.844 / 0.885 (w 11.88) | 0.847 / 0.909 (w 0.15) | 0.799 / 0.842 (w 3.41) |
| bootols | 0.138 / 0.157 (w 1.21) | 0.125 / 0.139 (w 2.79) | 0.147 / 0.168 (w 0.24) | 0.140 / 0.156 (w 0.56) |

## 3. Sparse linear regimes (90% intervals; nz = true non-zero coefficients, zero = true zeros)

| p=100 (N=2000, SNR 10): 200 datasets, exact support (median-prob) 0.98 | coef nz | coef zero | width nz | pred y* in | pred y* extrap (3x) | pred f in | pred f extrap | width y* in / oracle |
|---|---|---|---|---|---|---|---|---|
| sel_gN | 0.890 | 1.000 | 0.022 | 0.910 | 0.903 | 0.904 | 0.895 | 1.02 |
| sel_ref | 0.884 | 1.000 | 0.022 | 0.903 | 0.892 | 0.898 | 0.891 | 1.00 |
| bma_gN | 0.889 | 1.000 | 0.022 | 0.908 | 0.899 | 0.920 | 0.915 | 1.01 |
| bma_ref | 0.883 | 1.000 | 0.022 | 0.900 | 0.890 | 0.913 | 0.910 | 0.99 |
| sel_coded | 0.884 | 1.000 | 0.022 | - | - | - | - | - |
| full_ols | 0.887 | 0.902 | 0.022 | 0.904 | 0.896 | 0.907 | 0.907 | 1.03 |

| p=500: 100 datasets, exact support (median-prob) 0.91 | coef nz | coef zero | width nz | pred y* in | pred y* extrap (3x) | pred f in | pred f extrap | width y* in / oracle |
|---|---|---|---|---|---|---|---|---|
| sel_gN | 0.900 | 1.000 | 0.050 | 0.909 | 0.895 | 0.890 | 0.888 | 1.02 |
| sel_ref | 0.896 | 1.000 | 0.049 | 0.904 | 0.889 | 0.883 | 0.883 | 1.00 |
| bma_gN | 0.897 | 1.000 | 0.049 | 0.906 | 0.891 | 0.910 | 0.908 | 1.02 |
| bma_ref | 0.890 | 1.000 | 0.048 | 0.902 | 0.887 | 0.904 | 0.905 | 1.00 |
| sel_coded | 0.897 | 1.000 | 0.049 | - | - | - | - | - |
| full_ols | 0.893 | 0.900 | 0.056 | 0.909 | 0.903 | 0.906 | 0.905 | 1.16 |

| p=1000: 100 datasets, exact support (median-prob) 0.91 | coef nz | coef zero | width nz | pred y* in | pred y* extrap (3x) | pred f in | pred f extrap | width y* in / oracle |
|---|---|---|---|---|---|---|---|---|
| sel_gN | 0.902 | 1.000 | 0.070 | 0.907 | 0.896 | 0.892 | 0.894 | 1.02 |
| sel_ref | 0.899 | 1.000 | 0.070 | 0.904 | 0.893 | 0.893 | 0.889 | 1.01 |
| bma_gN | 0.901 | 1.000 | 0.070 | 0.906 | 0.895 | 0.915 | 0.913 | 1.02 |
| bma_ref | 0.896 | 1.000 | 0.069 | 0.904 | 0.895 | 0.913 | 0.909 | 1.01 |
| sel_coded | 0.901 | 1.000 | 0.070 | - | - | - | - | - |
| full_ols | 0.903 | 0.901 | 0.098 | 0.910 | 0.897 | 0.901 | 0.902 | 1.42 |

| weak p=100 (N=200, |beta| in .1-.5, sd 1): 200 datasets, exact support (median-prob) 0.11 | coef nz | coef zero | width nz | pred y* in | pred y* extrap (3x) | pred f in | pred f extrap | width y* in / oracle |
|---|---|---|---|---|---|---|---|---|
| sel_gN | 0.522 | 1.000 | 0.142 | 0.895 | 0.807 | 0.550 | 0.487 | 1.04 |
| sel_ref | 0.521 | 1.000 | 0.143 | 0.896 | 0.808 | 0.550 | 0.489 | 1.04 |
| bma_gN | 0.633 | 1.000 | 0.199 | 0.900 | 0.857 | 0.748 | 0.724 | 1.05 |
| bma_ref | 0.634 | 1.000 | 0.202 | 0.902 | 0.856 | 0.750 | 0.726 | 1.06 |
| sel_coded | 0.523 | 1.000 | 0.144 | - | - | - | - | - |
| full_ols | 0.904 | 0.903 | 0.330 | 0.903 | 0.901 | 0.904 | 0.904 | 1.44 |

| weak, BB(1,1) support prior: 200 datasets, exact support (median-prob) 0.14 | coef nz | coef zero | width nz | pred y* in | pred y* extrap (3x) | pred f in | pred f extrap | width y* in / oracle |
|---|---|---|---|---|---|---|---|---|
| sel_gN | 0.565 | 0.999 | 0.158 | 0.893 | 0.816 | 0.579 | 0.521 | 1.03 |
| sel_ref | 0.564 | 0.999 | 0.159 | 0.896 | 0.818 | 0.581 | 0.525 | 1.04 |
| bma_gN | 0.684 | 1.000 | 0.214 | 0.899 | 0.871 | 0.809 | 0.797 | 1.04 |
| bma_ref | 0.686 | 1.000 | 0.216 | 0.902 | 0.873 | 0.810 | 0.799 | 1.05 |
| sel_coded | 0.565 | 0.999 | 0.159 | - | - | - | - | - |
| full_ols | 0.904 | 0.903 | 0.330 | 0.903 | 0.901 | 0.904 | 0.904 | 1.44 |

| weak, Poisson(1) support prior (graph default): 200 datasets, exact support (median-prob) 0.06 | coef nz | coef zero | width nz | pred y* in | pred y* extrap (3x) | pred f in | pred f extrap | width y* in / oracle |
|---|---|---|---|---|---|---|---|---|
| sel_gN | 0.488 | 1.000 | 0.130 | 0.892 | 0.792 | 0.504 | 0.437 | 1.04 |
| sel_ref | 0.487 | 1.000 | 0.131 | 0.895 | 0.792 | 0.504 | 0.437 | 1.05 |
| bma_gN | 0.608 | 1.000 | 0.198 | 0.900 | 0.842 | 0.707 | 0.676 | 1.06 |
| bma_ref | 0.609 | 1.000 | 0.199 | 0.903 | 0.845 | 0.713 | 0.680 | 1.06 |
| sel_coded | 0.489 | 1.000 | 0.132 | - | - | - | - | - |
| full_ols | 0.904 | 0.903 | 0.330 | 0.903 | 0.901 | 0.904 | 0.904 | 1.44 |

| weak, BB(1,1) + local empirical-Bayes g: 200 datasets, exact support (median-prob) 0.13 | coef nz | coef zero | width nz | pred y* in | pred y* extrap (3x) | pred f in | pred f extrap | width y* in / oracle |
|---|---|---|---|---|---|---|---|---|
| sel_gN | 0.656 | 0.992 | 0.186 | 0.890 | 0.816 | 0.618 | 0.568 | 1.02 |
| sel_ref | 0.659 | 0.992 | 0.189 | 0.890 | 0.813 | 0.612 | 0.568 | 1.02 |
| bma_gN | 0.725 | 1.000 | 0.230 | 0.901 | 0.907 | 0.918 | 0.915 | 1.05 |
| bma_ref | 0.776 | 1.000 | 0.245 | 0.903 | 0.918 | 0.936 | 0.934 | 1.06 |
| sel_coded | 0.653 | 0.992 | 0.189 | - | - | - | - | - |
| full_ols | 0.904 | 0.903 | 0.330 | 0.903 | 0.901 | 0.904 | 0.904 | 1.44 |

| inclusion probability bin: fraction truly non-zero (n) | 0.0-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| weak p=100 (N=200, |beta| in .1-.5, sd 1) | 0.02 (19219) | 0.46 (89) | 0.62 (52) | 0.92 (24) | 0.93 (30) | 0.90 (31) | 0.96 (26) | 1.00 (25) | 1.00 (39) | 1.00 (181) |
| weak, BB(1,1) support prior | 0.01 (19038) | 0.27 (176) | 0.41 (64) | 0.60 (47) | 0.87 (30) | 0.68 (25) | 0.90 (30) | 0.97 (32) | 0.94 (47) | 1.00 (161) |
| weak, Poisson(1) support prior (graph default) | 0.02 (19308) | 0.77 (60) | 0.85 (27) | 0.89 (27) | 0.97 (35) | 1.00 (18) | 1.00 (21) | 1.00 (30) | 1.00 (35) | 1.00 (189) |
| weak, BB(1,1) + local empirical-Bayes g | 0.01 (16008) | 0.03 (2212) | 0.08 (574) | 0.16 (205) | 0.19 (119) | 0.32 (92) | 0.46 (74) | 0.57 (51) | 0.84 (67) | 0.92 (131) |

## 4. Structure probability: reported mass of the top structure vs empirical recovery

| source (n; mean reported mass -> recovery rate) | mass < .5 | .5 - .8 | .8 - .95 | > .95 | all |
|---|---|---|---|---|---|
| graph-model unified_autofe (21) | 0.42 -> 0.00 (3) | 0.61 -> 0.75 (4) | 0.90 -> 1.00 (11) | 0.97 -> 1.00 (3) | 0.79 -> 0.81 (21) |
| graph-model unified_classic (240) | 0.32 -> 0.23 (79) | 0.63 -> 0.39 (74) | 0.87 -> 0.73 (30) | 0.98 -> 0.72 (57) | 0.64 -> 0.46 (240) |
| graph-model unified_ode (8) | - | 0.70 -> 1.00 (1) | 0.91 -> 1.00 (6) | 0.96 -> 1.00 (1) | 0.89 -> 1.00 (8) |
| graph-model unified_sanity (80) | 0.36 -> 1.00 (3) | 0.71 -> 1.00 (24) | 0.85 -> 1.00 (44) | 0.98 -> 1.00 (9) | 0.81 -> 1.00 (80) |
| graph-model unified_single (19) | 0.26 -> 0.00 (7) | 0.58 -> 0.33 (6) | 0.92 -> 0.75 (4) | 0.99 -> 1.00 (2) | 0.58 -> 0.37 (19) |
| graph-model unified_wide (108) | 0.38 -> 0.32 (28) | 0.68 -> 0.80 (25) | 0.89 -> 0.82 (28) | 0.98 -> 0.89 (27) | 0.73 -> 0.70 (108) |
| linear MCMC (modal support) (600) | 0.27 -> 0.44 (279) | 0.65 -> 0.64 (176) | 0.87 -> 0.94 (87) | 0.99 -> 1.00 (58) | 0.54 -> 0.62 (600) |
| new graph runs (359) | 0.35 -> 0.61 (66) | 0.63 -> 0.91 (137) | 0.86 -> 0.76 (17) | 0.98 -> 1.00 (139) | 0.73 -> 0.88 (359) |
| older pipelines (macro / wide / complex) (702) | 0.31 -> 0.66 (358) | 0.65 -> 0.71 (184) | 0.89 -> 0.74 (88) | 0.98 -> 0.57 (72) | 0.54 -> 0.67 (702) |

| new graph runs: target | noise | n | mean mass | recovered | chains agree |
|---|---|---|---|---|---|
| kinetic m v^2/2 | 0.01 | 30 | 1.00 | 1.00 | 0.71 |
| kinetic m v^2/2 | 0.05 | 30 | 0.97 | 1.00 | 0.89 |
| sin x | 0.01 | 30 | 0.98 | 1.00 | 1.00 |
| sin x | 0.05 | 30 | 0.93 | 1.00 | 0.97 |
| pendulum 2pi sqrt(L/g) | 0.01 | 30 | 0.98 | 1.00 | 1.00 |
| pendulum 2pi sqrt(L/g) | 0.05 | 30 | 0.57 | 0.70 | 0.86 |
| x^2 + y^2 | 0.01 | 30 | 0.55 | 1.00 | 1.00 |
| x^2 + y^2 | 0.05 | 30 | 0.63 | 1.00 | 0.93 |
| Hill n=2 1.5 S^2/(1 + S^2) | 0.01 | 30 | 0.67 | 0.93 | 0.43 |
| Hill n=2 1.5 S^2/(1 + S^2) | 0.05 | 30 | 0.43 | 0.10 | 0.46 |
| Henderson-Hasselbalch 4.76 + log10(A/HA) | 0.01 | 30 | 0.66 | 0.97 | 0.94 |
| Henderson-Hasselbalch 4.76 + log10(A/HA) | 0.05 | 29 | 0.32 | 0.86 | 0.61 |

## 5. Predictions after structure search (new graph runs; 90% intervals; coverage of y* / f +- se over datasets, width of y* interval / oracle)

| all runs (359) | in: y* | in: f | in: width | extrap: y* | extrap: f | extrap: width (median) |
|---|---|---|---|---|---|---|
| map_gN | 0.962 +- 0.003 | 0.921 +- 0.009 | 1.19 | 0.938 +- 0.007 | 0.868 +- 0.016 | 1.31 |
| map_ref | 0.907 +- 0.003 | 0.874 +- 0.011 | 1.01 | 0.886 +- 0.006 | 0.845 +- 0.017 | 1.03 |
| bma_ref | 0.908 +- 0.003 | 0.913 +- 0.009 | 1.00 | 0.906 +- 0.004 | 0.914 +- 0.013 | 1.05 |

| recovered (316) | in: y* | in: f | in: width | extrap: y* | extrap: f | extrap: width (median) |
|---|---|---|---|---|---|---|
| map_gN | 0.968 +- 0.003 | 0.956 +- 0.007 | 1.28 | 0.961 +- 0.003 | 0.929 +- 0.013 | 1.38 |
| map_ref | 0.908 +- 0.004 | 0.909 +- 0.010 | 1.01 | 0.907 +- 0.003 | 0.904 +- 0.015 | 1.03 |
| bma_ref | 0.909 +- 0.004 | 0.926 +- 0.009 | 1.00 | 0.908 +- 0.003 | 0.933 +- 0.013 | 1.04 |

| not recovered (43) | in: y* | in: f | in: width | extrap: y* | extrap: f | extrap: width (median) |
|---|---|---|---|---|---|---|
| map_gN | 0.919 +- 0.009 | 0.663 +- 0.036 | 1.09 | 0.765 +- 0.041 | 0.417 +- 0.062 | 1.10 |
| map_ref | 0.898 +- 0.010 | 0.616 +- 0.035 | 1.02 | 0.737 +- 0.041 | 0.410 +- 0.061 | 1.03 |
| bma_ref | 0.902 +- 0.009 | 0.817 +- 0.029 | 1.02 | 0.888 +- 0.021 | 0.776 +- 0.057 | 1.12 |

## 6. The earlier NUTS posterior, re-measured (50 datasets per row; parameters a, b, th)

| equation | noise | 90% coverage per parameter | 95% | mean 90% |
|---|---|---|---|---|
| Michaelis-Menten 2 S/(0.5 + S) | 0.01 | 0.90 0.88 0.90 | 0.94 0.94 0.96 | 0.893 |
| Michaelis-Menten 2 S/(0.5 + S) | 0.05 | 0.86 0.90 0.88 | 0.94 0.94 0.94 | 0.880 |
| Gompertz 5 exp(-3 exp(-0.5 t)) | 0.01 | 0.92 0.92 0.90 0.90 | 0.96 0.94 0.96 0.94 | 0.910 |
| Gompertz 5 exp(-3 exp(-0.5 t)) | 0.05 | 0.92 0.94 0.90 0.88 | 0.96 0.96 0.96 0.98 | 0.910 |
| oscillator A cos(1.5 t) | 0.01 | 0.88 0.92 0.90 | 0.96 0.96 0.94 | 0.900 |
| oscillator A cos(1.5 t) | 0.05 | 0.94 0.96 0.88 | 0.96 0.98 0.94 | 0.927 |
| Haldane 2 S/(0.5 + S + S^2/3) | 0.01 | 0.94 0.94 0.96 0.96 | 1.00 0.96 1.00 1.00 | 0.950 |
| Haldane 2 S/(0.5 + S + S^2/3) | 0.05 | 0.84 0.92 0.86 0.86 | 0.90 0.92 0.92 0.90 | 0.870 |

## 7. Diagnosis: g and sigma (10 structures without inner constants x 200 datasets; 90% / 95% coverage of b; width / reference width)

| noise level (N = 300) | 0.002 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 |
|---|---|---|---|---|---|---|---|---|
| coded | 0.016 / 0.028 (w 1.00) | 0.085 / 0.107 (w 1.00) | 0.273 / 0.344 (w 1.00) | 0.586 / 0.680 (w 1.00) | 0.836 / 0.912 (w 1.00) | 0.875 / 0.941 (w 1.00) | 0.901 / 0.948 (w 1.00) | 0.897 / 0.949 (w 1.00) |
| gN | 0.997 / 1.000 (w 14.29) | 0.989 / 0.997 (w 5.80) | 0.970 / 0.991 (w 3.06) | 0.942 / 0.977 (w 1.78) | 0.912 / 0.963 (w 1.17) | 0.896 / 0.958 (w 1.04) | 0.905 / 0.953 (w 1.01) | 0.898 / 0.950 (w 1.00) |
| plug | 0.894 / 0.949 (w 1.00) | 0.900 / 0.952 (w 1.00) | 0.893 / 0.944 (w 1.00) | 0.910 / 0.957 (w 1.00) | 0.909 / 0.952 (w 1.00) | 0.893 / 0.950 (w 1.00) | 0.910 / 0.954 (w 1.00) | 0.894 / 0.946 (w 1.00) |
| zs | 0.894 / 0.950 (w 1.00) | 0.897 / 0.951 (w 1.00) | 0.898 / 0.946 (w 1.00) | 0.912 / 0.957 (w 1.00) | 0.911 / 0.951 (w 1.00) | 0.893 / 0.952 (w 1.00) | 0.910 / 0.953 (w 1.00) | 0.896 / 0.945 (w 1.00) |
| ref | 0.895 / 0.949 (w 1.00) | 0.901 / 0.952 (w 1.00) | 0.896 / 0.945 (w 1.00) | 0.911 / 0.958 (w 1.00) | 0.910 / 0.953 (w 1.00) | 0.894 / 0.951 (w 1.00) | 0.912 / 0.956 (w 1.00) | 0.896 / 0.947 (w 1.00) |

| N (noise 5%) | 10 | 20 | 50 | 100 | 300 |
|---|---|---|---|---|---|
| coded | 0.299 / 0.369 (w 0.84) | 0.411 / 0.494 (w 0.93) | 0.604 / 0.698 (w 0.97) | 0.725 / 0.812 (w 0.99) | 0.836 / 0.912 (w 1.00) |
| gN | 0.978 / 0.992 (w 3.19) | 0.967 / 0.989 (w 2.40) | 0.939 / 0.981 (w 1.74) | 0.908 / 0.964 (w 1.44) | 0.912 / 0.963 (w 1.17) |
| plug | 0.852 / 0.906 (w 0.88) | 0.884 / 0.939 (w 0.95) | 0.890 / 0.949 (w 0.98) | 0.900 / 0.954 (w 0.99) | 0.909 / 0.952 (w 1.00) |
| zs | 0.912 / 0.962 (w 1.08) | 0.909 / 0.960 (w 1.03) | 0.900 / 0.957 (w 1.01) | 0.905 / 0.957 (w 1.01) | 0.911 / 0.951 (w 1.00) |
| ref | 0.893 / 0.946 (w 1.00) | 0.901 / 0.955 (w 1.00) | 0.896 / 0.957 (w 1.00) | 0.905 / 0.956 (w 1.00) | 0.910 / 0.953 (w 1.00) |
