# The 64 added measured sets: tags and comparison

3,200 fits (10 methods, 5 folds), all finished, on three hosts; results/real_more/. Host factors before / after the nine methods: runner-4 1.145 / 1.121 (restarted once, 1.275 at resume), runner-5 1.02 / 1.43, runner-6 1.22 / 1.35. The timed methods (ours, Operon, PySR) got their budget from the first value, so on runners 5 and 6 less than 120 reference seconds late in the run.

**Fixed after the tags and before any comparison of methods:** same error and same methods as in notes/real_cells.md (capped at 1 per set, sets are the unit, 95% and 80% intervals, amount .01). First the 64 new sets alone, because nothing was tuned on them; then all 103 measured sets together. Equation and more evidence against ridge, lasso, boosting, Operon, PySR and TabPFN; split into wide / not wide, and into folds by object / random folds. Only 4 sets are wide: described, no interval.

## Tags (real_tags.py, rule unchanged)

| set | N | p | wide | few inputs (number) | ridge | few - ridge, median [80%] | P(> .01) | tag |
|---|---|---|---|---|---|---|---|---|
| auto93 | 82 | 26 | wide | 0.395 (4.4) | 0.310 | +0.074 [+0.011, +0.172] | 0.90 | dense |
| kc1-numeric | 145 | 86 | wide | 0.770 (5.8) | 0.522 | +0.190 [+0.055, +0.517] | 0.98 | dense |
| analcatdata_ncaa | 120 | 33 | wide | 0.674 (1.8) | 0.809 | -0.131 [-0.202, -0.074] | 0.00 | sparse |
| pak_census_districts | 136 | 31 | wide | 0.054 (7.8) | 0.060 | -0.006 [-0.013, +0.001] | 0.00 | sparse |
| Allstate_Claims_Severity | 1500 | 294 |  | 0.649 (7.0) | 0.522 | +0.126 [+0.102, +0.153] | 1.00 | dense |
| Diabetes(scikit-learn) | 442 | 10 |  | 0.524 (4.8) | 0.503 | +0.021 [+0.012, +0.030] | 0.94 | dense |
| baseball-pitcher | 176 | 15 |  | 0.882 (4.2) | 0.769 | +0.104 [+0.051, +0.188] | 1.00 | dense |
| basildon-house-prices-2025 | 1337 | 8 |  | 0.370 (4.0) | 0.352 | +0.018 [+0.012, +0.024] | 0.95 | dense |
| boston | 506 | 20 |  | 0.297 (8.8) | 0.275 | +0.022 [+0.014, +0.031] | 0.98 | dense |
| employee_salaries | 1500 | 3 |  | 0.793 (1.0) | 0.665 | +0.129 [+0.106, +0.152] | 1.00 | dense |
| munich-rent-index-1999 | 1500 | 7 |  | 0.546 (3.0) | 0.511 | +0.034 [+0.023, +0.046] | 1.00 | dense |
| particulate-matter-ukair-2017 | 1500 | 22 |  | 0.952 (9.4) | 0.925 | +0.027 [+0.016, +0.038] | 0.98 | dense |
| perfume-prices-europe-2026-10 | 261 | 29 |  | 0.646 (10.0) | 0.225 | +0.417 [+0.321, +0.525] | 1.00 | dense |
| vineyard | 52 | 2 |  | 0.563 (1.0) | 0.460 | +0.099 [+0.044, +0.166] | 0.98 | dense |
| Goodreads-Computer-Books | 1234 | 8 |  | 0.990 (2.6) | 0.987 | +0.003 [-0.001, +0.008] | 0.03 | nls |
| Minneapolis-Air-Quality-Survey | 1500 | 12 |  | 1.001 (0.4) | 1.006 | -0.006 [-0.019, +0.011] | 0.11 | nls |
| SAT11-HAND-runtime-regression | 1500 | 117 |  | 1.102 (9.4) | 65.577 | -61.731 [-91.745, -40.356] | 0.00 | nls |
| arsenic-male-bladder | 559 | 3 |  | 0.992 (0.8) | 1.093 | -0.098 [-0.142, -0.066] | 0.00 | nls |
| bengaluru_real_estate_price | 1500 | 6 |  | 1.157 (1.0) | 0.975 | +0.152 [+0.088, +0.315] | 1.00 | nls |
| california_house_price | 1500 | 14 |  | 2.330 (0.2) | 1.152 | +0.960 [+0.529, +2.127] | 1.00 | nls |
| cholesterol | 297 | 18 |  | 0.996 (3.2) | 0.978 | +0.020 [-0.017, +0.051] | 0.64 | nls |
| humans_numeric | 75 | 14 |  | 1.000 (0.0) | 1.025 | -0.024 [-0.040, -0.011] | 0.00 | nls |
| medicaid-dental-paid-by-state-2018-2024 | 1500 | 14 |  | 0.990 (2.8) | 0.993 | +0.000 [-0.019, +0.011] | 0.13 | nls |
| nyc-taxi-green-dec-2016 | 1500 | 7 |  | 1.010 (1.0) | 0.996 | +0.014 [+0.004, +0.026] | 0.68 | nls |
| quake | 1500 | 3 |  | 0.993 (1.0) | 0.996 | -0.003 [-0.005, -0.000] | 0.00 | nls |
| visualizing_ethanol | 88 | 2 |  | 1.024 (0.2) | 1.004 | +0.018 [-0.001, +0.043] | 0.70 | nls |
| yprop_4_1 | 1500 | 197 |  | 0.982 (2.0) | 1.006 | -0.021 [-0.055, +0.002] | 0.04 | nls |
| 18ProductivityPrediction | 1197 | 19 |  | 0.771 (8.4) | 0.771 | +0.000 [-0.007, +0.007] | 0.03 | sparse |
| CPMP-2015-regression | 1500 | 25 |  | 0.799 (9.8) | 0.799 | -0.001 [-0.007, +0.006] | 0.02 | sparse |
| FacultySalaries | 50 | 3 |  | 0.145 (1.0) | 0.162 | -0.015 [-0.032, -0.004] | 0.00 | sparse |
| SGEMM_GPU_kernel_performance | 1500 | 14 |  | 0.627 (6.6) | 0.628 | -0.001 [-0.006, +0.004] | 0.00 | sparse |
| SoilKsatDB | 1500 | 9 |  | 0.805 (3.0) | 0.803 | +0.002 [-0.005, +0.008] | 0.04 | sparse |
| Tallo | 1500 | 40 |  | 0.301 (9.2) | 0.307 | -0.006 [-0.010, -0.003] | 0.00 | sparse |
| avocado_sales | 1500 | 12 |  | 0.619 (5.0) | 0.627 | -0.008 [-0.018, -0.000] | 0.00 | sparse |
| baskball | 96 | 4 |  | 0.619 (2.0) | 0.697 | -0.074 [-0.112, -0.047] | 0.00 | sparse |
| fishcatch | 158 | 11 |  | 0.074 (4.8) | 0.072 | +0.002 [-0.001, +0.005] | 0.00 | sparse |
| fps_benchmark | 1500 | 58 |  | 0.724 (5.0) | 0.722 | +0.002 [-0.006, +0.009] | 0.08 | sparse |
| health_insurance | 1500 | 19 |  | 0.680 (5.4) | 0.677 | +0.003 [-0.003, +0.009] | 0.06 | sparse |
| socmob | 1156 | 35 |  | 0.419 (9.2) | 0.468 | -0.047 [-0.076, -0.025] | 0.00 | sparse |
| transplant | 131 | 2 |  | 0.278 (1.0) | 0.289 | -0.011 [-0.016, -0.004] | 0.00 | sparse |
| video_transcoding | 1500 | 22 |  | 0.475 (9.2) | 0.474 | +0.002 [-0.002, +0.006] | 0.00 | sparse |
| 1000-Cameras-Dataset | 1036 | 11 |  | 0.731 (4.2) | 0.727 | +0.004 [-0.006, +0.013] | 0.21 | unclear |
| ASP-POTASSCO-regression | 1500 | 142 |  | 0.853 (9.2) | 0.831 | +0.025 [-0.018, +0.058] | 0.69 | unclear |
| CSM | 187 | 12 |  | 0.465 (3.8) | 0.472 | -0.003 [-0.045, +0.027] | 0.29 | unclear |
| GeographicalOriginalofMusic | 1059 | 116 |  | 0.840 (9.2) | 0.824 | +0.016 [-0.000, +0.033] | 0.68 | unclear |
| HappinessRank_2015 | 158 | 15 |  | 0.250 (5.4) | 0.229 | +0.020 [+0.002, +0.040] | 0.76 | unclear |
| Lisbon-House-Prices | 246 | 19 |  | 0.335 (8.8) | 0.324 | +0.011 [+0.001, +0.020] | 0.54 | unclear |
| Nintendo3DS-Games | 138 | 14 |  | 0.672 (4.4) | 0.620 | +0.043 [-0.000, +0.116] | 0.83 | unclear |
| QSAR_Bioconcentration_regression | 779 | 9 |  | 0.352 (2.6) | 0.346 | +0.006 [-0.000, +0.012] | 0.19 | unclear |
| Riga-real-estate-dataset | 1500 | 35 |  | 0.354 (7.0) | 0.348 | +0.007 [-0.001, +0.014] | 0.30 | unclear |
| UCI-student-performance-por | 649 | 39 |  | 0.740 (7.2) | 0.724 | +0.015 [-0.005, +0.036] | 0.63 | unclear |
| analcatdata_apnea3 | 450 | 8 |  | 0.686 (2.0) | 0.680 | +0.007 [-0.005, +0.017] | 0.34 | unclear |
| analcatdata_chlamydia | 100 | 14 |  | 0.872 (6.6) | 0.865 | +0.009 [-0.042, +0.054] | 0.49 | unclear |
| baseball-hitter | 263 | 19 |  | 0.674 (6.2) | 0.628 | +0.042 [+0.002, +0.097] | 0.84 | unclear |
| benzo32 | 195 | 32 |  | 0.682 (5.4) | 0.663 | +0.018 [-0.030, +0.068] | 0.59 | unclear |
| colleges_usnews | 777 | 18 |  | 0.586 (7.4) | 0.568 | +0.017 [+0.007, +0.031] | 0.80 | unclear |
| compare_ac_us_air_conditioners_heat_pumps_2026 | 265 | 13 |  | 0.313 (3.8) | 0.296 | +0.017 [+0.006, +0.029] | 0.80 | unclear |
| diamonds | 1500 | 23 |  | 0.148 (8.8) | 0.130 | +0.021 [-0.008, +0.040] | 0.72 | unclear |
| kegg_metabolic_directed | 1500 | 19 |  | 0.489 (7.4) | 0.487 | +0.002 [-0.008, +0.012] | 0.15 | unclear |
| liver-disorders | 345 | 5 |  | 0.868 (2.0) | 0.871 | -0.003 [-0.028, +0.022] | 0.25 | unclear |
| pubexpendat | 48 | 6 |  | 0.700 (2.0) | 0.788 | -0.077 [-0.211, +0.020] | 0.13 | unclear |
| qsar_aquatic_toxicity | 546 | 8 |  | 0.556 (4.0) | 0.545 | +0.012 [-0.003, +0.025] | 0.56 | unclear |
| ucs_scm_mt | 437 | 15 |  | 0.286 (6.4) | 0.277 | +0.009 [-0.002, +0.020] | 0.45 | unclear |
| us_crime | 1500 | 100 |  | 0.369 (8.8) | 0.354 | +0.015 [+0.008, +0.023] | 0.81 | unclear |
Counter({('not wide', 'unclear'): 23, ('not wide', 'sparse'): 14, ('not wide', 'nls'): 13, ('not wide', 'dense'): 10, ('wide', 'sparse'): 2, ('wide', 'dense'): 2})

## Comparison: the 64 new sets alone

### 64 sets

| method | error | sets worse than the mean | gain of ours over it: median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|
| tabpfn | 0.461 | 3 | -0.128 | -0.172 to -0.092 | -0.156 to -0.104 | 0.00 | BEHIND |
| gbm | 0.549 | 8 | -0.041 | -0.085 to -0.001 | -0.069 to -0.015 | 0.01 | BEHIND |
| operon_mdl | 0.567 | 12 | -0.022 | -0.075 to +0.021 | -0.054 to +0.006 | 0.07 | open |
| dense_or | 0.571 | 7 | -0.018 | -0.044 to -0.006 | -0.033 to -0.010 | 0.00 | BEHIND |
| pysr_pick | 0.581 | 11 | -0.010 | -0.047 to +0.027 | -0.033 to +0.013 | 0.13 | open |
| operon_length | 0.584 | 11 | -0.006 | -0.059 to +0.037 | -0.038 to +0.022 | 0.24 | open |
| ours | 0.591 | 9 |  | | | |  |
| operon_bic | 0.605 | 17 | +0.015 | -0.041 to +0.065 | -0.020 to +0.047 | 0.58 | open |
| pysr | 0.613 | 8 | +0.022 | -0.018 to +0.062 | -0.003 to +0.048 | 0.73 | open |
| lasso | 0.618 | 2 | +0.025 | -0.020 to +0.083 | -0.005 to +0.061 | 0.73 | open |
| dense | 0.619 | 7 | +0.027 | -0.020 to +0.085 | -0.004 to +0.062 | 0.75 | open |
| ridge | 0.624 | 7 | +0.032 | -0.014 to +0.089 | +0.001 to +0.067 | 0.81 | ahead, amount open |
| boom_all | 0.632 | 8 | +0.040 | -0.006 to +0.096 | +0.010 to +0.075 | 0.90 | ahead, amount open |
| linear | 0.637 | 9 | +0.044 | +0.003 to +0.099 | +0.016 to +0.078 | 0.94 | ahead by the amount |
| susier_all | 0.640 | 7 | +0.048 | +0.005 to +0.103 | +0.019 to +0.082 | 0.96 | ahead by the amount |
| susier | 0.659 | 8 | +0.065 | +0.022 to +0.126 | +0.036 to +0.103 | 1.00 | ahead by the amount |
| boom | 0.662 | 9 | +0.069 | +0.027 to +0.130 | +0.040 to +0.106 | 1.00 | ahead by the amount |

### Mean error by cell (sets)

| method | wide, sparse (2) | wide, dense (2) | not wide, sparse (14) | not wide, dense (10) | not wide, unclear (23) | not wide, nls (13) |
|---|---|---|---|---|---|---|
| tabpfn | 0.249 | 0.595 | 0.350 | 0.474 | 0.378 | 0.732 |
| gbm | 0.401 | 0.623 | 0.438 | 0.583 | 0.478 | 0.780 |
| operon_mdl | 0.526 | 0.771 | 0.428 | 0.522 | 0.507 | 0.834 |
| dense_or | 0.455 | 0.432 | 0.426 | 0.520 | 0.546 | 0.847 |
| pysr_pick | 0.531 | 0.787 | 0.430 | 0.557 | 0.517 | 0.849 |
| operon_length | 0.580 | 0.872 | 0.446 | 0.585 | 0.496 | 0.842 |
| ours | 0.454 | 0.702 | 0.428 | 0.557 | 0.565 | 0.842 |
| operon_bic | 0.590 | 0.737 | 0.465 | 0.603 | 0.515 | 0.899 |
| pysr | 0.533 | 0.704 | 0.487 | 0.609 | 0.557 | 0.850 |
| lasso | 0.352 | 0.452 | 0.527 | 0.526 | 0.545 | 0.981 |
| dense | 0.419 | 0.379 | 0.529 | 0.524 | 0.541 | 0.993 |
| ridge | 0.435 | 0.416 | 0.535 | 0.521 | 0.548 | 0.994 |
| boom_all | 0.371 | 0.430 | 0.532 | 0.554 | 0.562 | 0.995 |
| linear | 0.371 | 0.646 | 0.527 | 0.541 | 0.563 | 0.997 |
| susier_all | 0.383 | 0.534 | 0.532 | 0.594 | 0.560 | 0.989 |
| susier | 0.383 | 0.703 | 0.536 | 0.600 | 0.591 | 0.991 |
| boom | 0.373 | 0.706 | 0.542 | 0.572 | 0.608 | 0.996 |

### Gain of the equation (ours) and of more evidence (dense_or) over the others

| sets | ours | other | median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|
| - | all: ours 0.591 | all: dense_or 0.571 | measured: ours 0.591 | measured: dense_or 0.571 | measured, wide: ours 0.578 | measured, wide: dense_or 0.443 | measured, not wide: ours 0.592 | measured, not wide: dense_or 0.579 | added, all: ours 0.591 | added, all: dense_or 0.571 | added, not wide: ours 0.592 | added, not wide: dense_or 0.579 | added, folds by object: ours 0.675 | added, folds by object: dense_or 0.663 | added, random folds: ours 0.565 | added, random folds: dense_or 0.542 |
| added, all (64) | ours | ridge | +0.032 | -0.014 to +0.089 | +0.001 to +0.067 | 0.81 | ahead, amount open |
| added, all (64) | ours | lasso | +0.025 | -0.020 to +0.083 | -0.005 to +0.061 | 0.73 | open |
| added, all (64) | ours | gbm | -0.041 | -0.085 to -0.001 | -0.069 to -0.015 | 0.01 | BEHIND |
| added, all (64) | ours | operon_mdl | -0.022 | -0.075 to +0.021 | -0.054 to +0.006 | 0.07 | open |
| added, all (64) | ours | pysr_pick | -0.010 | -0.047 to +0.027 | -0.033 to +0.013 | 0.13 | open |
| added, all (64) | ours | tabpfn | -0.128 | -0.172 to -0.092 | -0.156 to -0.104 | 0.00 | BEHIND |
| added, all (64) | dense_or | ridge | +0.051 | +0.011 to +0.106 | +0.024 to +0.084 | 0.98 | ahead by the amount |
| added, all (64) | dense_or | lasso | +0.045 | +0.005 to +0.100 | +0.018 to +0.078 | 0.95 | ahead by the amount |
| added, all (64) | dense_or | gbm | -0.021 | -0.070 to +0.024 | -0.052 to +0.008 | 0.09 | open |
| added, all (64) | dense_or | operon_mdl | -0.002 | -0.059 to +0.047 | -0.037 to +0.029 | 0.31 | open |
| added, all (64) | dense_or | pysr_pick | +0.010 | -0.033 to +0.054 | -0.017 to +0.038 | 0.50 | open |
| added, all (64) | dense_or | tabpfn | -0.109 | -0.156 to -0.065 | -0.139 to -0.080 | 0.00 | BEHIND |
| added, not wide (60) | ours | ridge | +0.044 | -0.001 to +0.104 | +0.014 to +0.080 | 0.93 | ahead by the amount |
| added, not wide (60) | ours | lasso | +0.038 | -0.006 to +0.099 | +0.009 to +0.075 | 0.89 | ahead, amount open |
| added, not wide (60) | ours | gbm | -0.039 | -0.086 to +0.003 | -0.069 to -0.012 | 0.01 | BEHIND |
| added, not wide (60) | ours | operon_mdl | -0.028 | -0.084 to +0.017 | -0.062 to +0.002 | 0.05 | open |
| added, not wide (60) | ours | pysr_pick | -0.016 | -0.055 to +0.023 | -0.041 to +0.008 | 0.08 | open |
| added, not wide (60) | ours | tabpfn | -0.126 | -0.172 to -0.089 | -0.155 to -0.101 | 0.00 | BEHIND |
| added, not wide (60) | dense_or | ridge | +0.056 | +0.014 to +0.114 | +0.028 to +0.091 | 0.98 | ahead by the amount |
| added, not wide (60) | dense_or | lasso | +0.051 | +0.009 to +0.109 | +0.023 to +0.086 | 0.97 | ahead by the amount |
| added, not wide (60) | dense_or | gbm | -0.027 | -0.077 to +0.019 | -0.059 to +0.003 | 0.06 | open |
| added, not wide (60) | dense_or | operon_mdl | -0.016 | -0.073 to +0.031 | -0.051 to +0.015 | 0.14 | open |
| added, not wide (60) | dense_or | pysr_pick | -0.004 | -0.046 to +0.039 | -0.030 to +0.023 | 0.25 | open |
| added, not wide (60) | dense_or | tabpfn | -0.114 | -0.162 to -0.073 | -0.144 to -0.087 | 0.00 | BEHIND |
| added, folds by object (15) | ours | ridge | +0.065 | -0.017 to +0.174 | +0.011 to +0.131 | 0.90 | ahead by the amount |
| added, folds by object (15) | ours | lasso | +0.057 | -0.025 to +0.167 | +0.002 to +0.125 | 0.86 | ahead, amount open |
| added, folds by object (15) | ours | gbm | -0.036 | -0.146 to +0.033 | -0.103 to +0.012 | 0.11 | open |
| added, folds by object (15) | ours | operon_mdl | +0.003 | -0.036 to +0.039 | -0.019 to +0.025 | 0.32 | open |
| added, folds by object (15) | ours | pysr_pick | +0.017 | -0.036 to +0.073 | -0.017 to +0.053 | 0.61 | open |
| added, folds by object (15) | ours | tabpfn | -0.078 | -0.175 to +0.002 | -0.138 to -0.028 | 0.02 | BEHIND |
| added, folds by object (15) | dense_or | ridge | +0.076 | +0.010 to +0.180 | +0.030 to +0.139 | 0.97 | ahead by the amount |
| added, folds by object (15) | dense_or | lasso | +0.068 | +0.001 to +0.174 | +0.021 to +0.132 | 0.95 | ahead by the amount |
| added, folds by object (15) | dense_or | gbm | -0.024 | -0.153 to +0.076 | -0.103 to +0.038 | 0.24 | open |
| added, folds by object (15) | dense_or | operon_mdl | +0.015 | -0.031 to +0.060 | -0.013 to +0.044 | 0.60 | open |
| added, folds by object (15) | dense_or | pysr_pick | +0.029 | -0.043 to +0.112 | -0.017 to +0.079 | 0.70 | open |
| added, folds by object (15) | dense_or | tabpfn | -0.065 | -0.179 to +0.028 | -0.136 to -0.005 | 0.06 | BEHIND |
| added, random folds (49) | ours | ridge | +0.020 | -0.032 to +0.089 | -0.014 to +0.062 | 0.64 | open |
| added, random folds (49) | ours | lasso | +0.014 | -0.036 to +0.084 | -0.019 to +0.056 | 0.56 | open |
| added, random folds (49) | ours | gbm | -0.041 | -0.090 to +0.005 | -0.072 to -0.012 | 0.02 | BEHIND |
| added, random folds (49) | ours | operon_mdl | -0.030 | -0.098 to +0.026 | -0.071 to +0.007 | 0.08 | open |
| added, random folds (49) | ours | pysr_pick | -0.018 | -0.064 to +0.026 | -0.047 to +0.009 | 0.09 | open |
| added, random folds (49) | ours | tabpfn | -0.142 | -0.192 to -0.105 | -0.173 to -0.117 | 0.00 | BEHIND |
| added, random folds (49) | dense_or | ridge | +0.042 | -0.003 to +0.108 | +0.012 to +0.081 | 0.91 | ahead by the amount |
| added, random folds (49) | dense_or | lasso | +0.036 | -0.009 to +0.103 | +0.006 to +0.076 | 0.86 | ahead, amount open |
| added, random folds (49) | dense_or | gbm | -0.019 | -0.070 to +0.029 | -0.051 to +0.013 | 0.12 | open |
| added, random folds (49) | dense_or | operon_mdl | -0.008 | -0.080 to +0.055 | -0.052 to +0.033 | 0.29 | open |
| added, random folds (49) | dense_or | pysr_pick | +0.004 | -0.047 to +0.056 | -0.028 to +0.036 | 0.40 | open |
| added, random folds (49) | dense_or | tabpfn | -0.121 | -0.174 to -0.074 | -0.154 to -0.091 | 0.00 | BEHIND |


**All 103 measured sets** (39 older, 64 added), gain, 95%:

| over | equation | more evidence |
|---|---|---|
| ridge | +.026 (-.009 to +.066) | +.046 (+.017 to +.084) |
| lasso | +.022 (-.011 to +.062) | +.043 (+.013 to +.080) |
| boosting | -.032 (-.065 to +.004) | -.011 (-.046 to +.026) |
| Operon | -.005 (-.040 to +.023) | +.015 (-.023 to +.050) |
| PySR | +.008 (-.018 to +.034) | +.029 (-.002 to +.061) |
| TabPFN | -.116 (-.147 to -.089) | -.095 (-.129 to -.065) |

- **The lead over Operon and PySR on the 39 older sets (+.021, +.037) did not repeat on the 64 new ones** (-.022, -.010, both open). On all 103 neither is separable from us. The older statement "ahead of Operon and PySR" must not be used any more.
- Boosting is ahead of the equation on the new sets (-.041, -.085 to -.001). TabPFN is far ahead of everything.
- More evidence is ahead of ridge and lasso also on new sets (+.051, +.045) and better than the equation (+.018).
- Drift of the hosts: on runners 5 and 6 the timed methods got up to 29% and 10% less work late in the run than planned; ours, Operon and PySR alike.

## Where the loss is (exploratory: groups formed after the comparison)

Squared and absolute error, gain of the equation, 95%:

| error | sets | ours | operon | pysr | gbm | tabpfn |
|---|---|---|---|---|---|---|
| squared | added 64 (64) | 0.591 | -0.022 (-0.075 to +0.021) | -0.010 (-0.047 to +0.027) | -0.041 (-0.085 to -0.001) | -0.128 (-0.172 to -0.092) |
| squared | added, normal in all folds (33) | 0.571 | +0.015 (-0.023 to +0.057) | +0.031 (-0.009 to +0.085) | +0.010 (-0.045 to +0.065) | -0.092 (-0.139 to -0.048) |
| squared | added, lognormal in some fold (31) | 0.611 | -0.062 (-0.160 to +0.014) | -0.054 (-0.113 to -0.009) | -0.095 (-0.161 to -0.046) | -0.166 (-0.239 to -0.113) |
| squared | all measured 103 (103) | 0.548 | -0.005 (-0.040 to +0.023) | +0.008 (-0.018 to +0.034) | -0.032 (-0.066 to +0.004) | -0.116 (-0.147 to -0.089) |
| absolute | added 64 (64) | 0.677 | +0.016 (-0.021 to +0.049) | +0.031 (+0.008 to +0.062) | +0.003 (-0.026 to +0.031) | -0.088 (-0.118 to -0.066) |
| absolute | added, normal in all folds (33) | 0.682 | +0.018 (+0.001 to +0.042) | +0.037 (+0.012 to +0.092) | +0.027 (-0.011 to +0.069) | -0.075 (-0.102 to -0.051) |
| absolute | added, lognormal in some fold (31) | 0.673 | +0.013 (-0.061 to +0.077) | +0.025 (-0.013 to +0.050) | -0.021 (-0.067 to +0.007) | -0.101 (-0.157 to -0.066) |
| absolute | all measured 103 (103) | 0.654 | +0.016 (-0.008 to +0.037) | +0.034 (+0.018 to +0.054) | -0.000 (-0.024 to +0.028) | -0.086 (-0.107 to -0.069) |

- Where our fit chose normal noise in every fold we are level with Operon or ahead; the loss is in the 31 sets where it chose lognormal noise in at least one fold. In ABSOLUTE error that loss is gone. The lognormal fit minimises error on the log scale; squared error is decided by the few largest y.
- **Tested and refuted:** that we lose because the lognormal answer is the conditional median. Predicting the mean, mu exp(sigma^2 / 2), does not help: added lognormal sets .611 -> .628 (gain -.015, 80% -.032 to -.004), all measured .548 -> .552 (`real_lognormal.py`, stored fits). Nothing to change there.
- Not known: whether the normal-noise answer on the same folds would do better (its predictions were not stored). That needs new fits.
- Single causes seen: analcatdata_chlamydia 1.05 against Operon .12 (100 rows, a table of counts by age, sex and race: products of dummies); baseball-hitter has ONE row predicted far off (fold 4: 53,700, .47 without it), so 1.3e4, capped at 1; Goodreads: the target is 0 for books without ratings, a step in one input that Operon writes as exp(-large x1) and we leave out; SGEMM .58 against .11: products of several tuning factors.
- The visible fall to the first stage occurs in 1 of the 320 folds here (Minneapolis fold 1).


### squared error / training mean

| sets | n | ours | mean | operon | pysr | tabpfn | gbm | ridge | gain of the mean over ours, 80% / 95% | mean against Operon |
|---|---|---|---|---|---|---|---|---|---|---|
| older, normal in all folds | 20 | 0.531 | 0.531 | 0.554 | 0.575 | 0.456 | 0.506 | 0.539 |  | +0.021 (+0.002..+0.048 / -0.008..+0.069) |
| older, lognormal in some fold | 19 | 0.420 | 0.417 | 0.441 | 0.450 | 0.304 | 0.417 | 0.443 | +0.003 (+0.001..+0.006 / +0.000..+0.008) | +0.024 (+0.009..+0.041 / +0.000..+0.052) |
| added, normal | 33 | 0.571 | 0.571 | 0.587 | 0.605 | 0.479 | 0.582 | 0.641 |  | +0.015 (-0.008..+0.041 / -0.023..+0.057) |
| added, lognormal | 31 | 0.611 | 0.628 | 0.546 | 0.555 | 0.442 | 0.514 | 0.606 | -0.015 (-0.032..-0.004 / -0.044..+0.000) | -0.079 (-0.143..-0.026 / -0.183..+0.002) |
| all measured | 103 | 0.548 | 0.552 | 0.542 | 0.556 | 0.431 | 0.516 | 0.574 | -0.004 (-0.009..-0.001 / -0.013..+0.001) | -0.009 (-0.032..+0.010 / -0.047..+0.020) |

### absolute error / training median

| sets | n | ours | mean | operon | pysr | tabpfn | gbm | ridge | gain of the mean over ours, 80% / 95% | mean against Operon |
|---|---|---|---|---|---|---|---|---|---|---|
| older, normal in all folds | 20 | 0.686 | 0.686 | 0.698 | 0.719 | 0.616 | 0.658 | 0.700 |  | +0.011 (-0.000..+0.025 / -0.006..+0.033) |
| older, lognormal in some fold | 19 | 0.541 | 0.543 | 0.560 | 0.586 | 0.448 | 0.562 | 0.627 | -0.002 (-0.005..+0.001 / -0.006..+0.003) | +0.017 (+0.005..+0.030 / -0.002..+0.038) |
| added, normal | 33 | 0.682 | 0.682 | 0.701 | 0.722 | 0.607 | 0.709 | 0.767 |  | +0.018 (+0.006..+0.033 / +0.001..+0.042) |
| added, lognormal | 31 | 0.673 | 0.702 | 0.685 | 0.696 | 0.569 | 0.649 | 0.755 | -0.027 (-0.046..-0.016 / -0.058..-0.012) | -0.016 (-0.061..+0.023 / -0.090..+0.048) |
| all measured | 103 | 0.654 | 0.663 | 0.669 | 0.688 | 0.568 | 0.654 | 0.724 | -0.009 (-0.014..-0.005 / -0.019..-0.004) | +0.007 (-0.008..+0.020 / -0.017..+0.028) |
