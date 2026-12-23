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

## Full report (real_more_report.py): every method, both errors, cells, worst sets, length

Nothing is tuned on these results before the owner has seen them.
- **Repeats on the 64 new sets**: more evidence is ahead of all five linear methods in both errors, and of PySR in absolute error. **Does not repeat**: the lead over Operon and PySR in squared error.
- The equation alone is worst where a line is enough (12 new "linear" sets: .490, ridge .397, more evidence .402) and where the law is nonlinear (17 sets: .722, TabPFN .473, boosting .593, Operon .649).
- Worst against ridge: ONE row makes the whole loss on baseball-hitter and 57 to 77% of it on Lisbon-House-Prices, analcatdata_chlamydia and kc1-numeric; whole folds on ASP-POTASSCO, benzo32, perfume, CSM, Allstate, Diabetes.
- Length on one count: ours 20 tokens on the new sets, Operon 26, PySR 16. We are shorter than Operon on 70% of the sets, than PySR on 20%.

### 64 new sets, squared error: equation 0.591, more evidence 0.571

| over | its error | equation, gain | 80% | 95% | more evidence, gain | 80% | 95% |
|---|---|---|---|---|---|---|---|
| tabpfn | 0.461 | -0.128 | -0.156 to -0.104 | -0.172 to -0.092 | -0.109 | -0.139 to -0.080 | -0.156 to -0.065 |
| gbm | 0.549 | -0.041 | -0.069 to -0.015 | -0.085 to -0.001 | -0.021 | -0.052 to +0.008 | -0.070 to +0.024 |
| operon | 0.567 | -0.022 | -0.054 to +0.006 | -0.075 to +0.021 | -0.002 | -0.037 to +0.029 | -0.059 to +0.047 |
| pysr | 0.581 | -0.010 | -0.033 to +0.013 | -0.047 to +0.027 | +0.010 | -0.017 to +0.038 | -0.033 to +0.054 |
| ridge | 0.624 | +0.032 | +0.001 to +0.067 | -0.014 to +0.089 | +0.051 | +0.024 to +0.084 | +0.011 to +0.106 |
| lasso | 0.618 | +0.025 | -0.005 to +0.061 | -0.020 to +0.083 | +0.045 | +0.018 to +0.078 | +0.005 to +0.100 |
| linear | 0.637 | +0.044 | +0.016 to +0.078 | +0.003 to +0.099 | +0.064 | +0.037 to +0.098 | +0.024 to +0.119 |
| boom | 0.632 | +0.040 | +0.010 to +0.075 | -0.006 to +0.096 | +0.059 | +0.033 to +0.092 | +0.021 to +0.113 |
| susier | 0.640 | +0.048 | +0.019 to +0.082 | +0.005 to +0.103 | +0.068 | +0.040 to +0.101 | +0.026 to +0.122 |

### 64 new sets, absolute error: equation 0.677, more evidence 0.669

| over | its error | equation, gain | 80% | 95% | more evidence, gain | 80% | 95% |
|---|---|---|---|---|---|---|---|
| tabpfn | 0.588 | -0.088 | -0.107 to -0.073 | -0.118 to -0.066 | -0.080 | -0.099 to -0.064 | -0.111 to -0.057 |
| gbm | 0.680 | +0.003 | -0.015 to +0.021 | -0.026 to +0.031 | +0.011 | -0.008 to +0.030 | -0.020 to +0.041 |
| operon | 0.693 | +0.016 | -0.006 to +0.037 | -0.021 to +0.049 | +0.024 | +0.001 to +0.045 | -0.014 to +0.058 |
| pysr | 0.709 | +0.031 | +0.017 to +0.049 | +0.008 to +0.062 | +0.039 | +0.024 to +0.058 | +0.016 to +0.071 |
| ridge | 0.761 | +0.082 | +0.057 to +0.113 | +0.045 to +0.132 | +0.090 | +0.066 to +0.120 | +0.055 to +0.139 |
| lasso | 0.761 | +0.082 | +0.057 to +0.113 | +0.044 to +0.132 | +0.090 | +0.066 to +0.120 | +0.054 to +0.139 |
| linear | 0.761 | +0.082 | +0.058 to +0.112 | +0.046 to +0.132 | +0.090 | +0.067 to +0.120 | +0.056 to +0.139 |
| boom | 0.761 | +0.082 | +0.057 to +0.112 | +0.046 to +0.131 | +0.090 | +0.067 to +0.119 | +0.056 to +0.138 |
| susier | 0.768 | +0.089 | +0.064 to +0.118 | +0.053 to +0.137 | +0.097 | +0.073 to +0.126 | +0.061 to +0.145 |

### 39 older sets, squared error: equation 0.477, more evidence 0.455

| over | its error | equation, gain | 80% | 95% | more evidence, gain | 80% | 95% |
|---|---|---|---|---|---|---|---|
| tabpfn | 0.382 | -0.094 | -0.120 to -0.071 | -0.137 to -0.059 | -0.071 | -0.098 to -0.049 | -0.116 to -0.038 |
| gbm | 0.462 | -0.017 | -0.050 to +0.024 | -0.067 to +0.051 | +0.005 | -0.026 to +0.044 | -0.042 to +0.069 |
| operon | 0.499 | +0.021 | +0.009 to +0.037 | +0.002 to +0.049 | +0.042 | +0.022 to +0.070 | +0.013 to +0.091 |
| pysr | 0.514 | +0.037 | +0.019 to +0.057 | +0.010 to +0.071 | +0.058 | +0.035 to +0.087 | +0.024 to +0.105 |
| ridge | 0.492 | +0.015 | -0.016 to +0.047 | -0.033 to +0.066 | +0.036 | +0.012 to +0.065 | -0.002 to +0.081 |
| lasso | 0.493 | +0.016 | -0.014 to +0.047 | -0.029 to +0.065 | +0.037 | +0.014 to +0.065 | +0.002 to +0.081 |
| linear | 0.503 | +0.025 | -0.001 to +0.055 | -0.015 to +0.073 | +0.047 | +0.026 to +0.073 | +0.015 to +0.089 |
| boom | 0.509 | +0.032 | +0.006 to +0.061 | -0.008 to +0.078 | +0.054 | +0.030 to +0.081 | +0.018 to +0.097 |
| susier | 0.524 | +0.046 | +0.020 to +0.075 | +0.006 to +0.092 | +0.068 | +0.042 to +0.097 | +0.029 to +0.112 |

### 39 older sets, absolute error: equation 0.615, more evidence 0.600

| over | its error | equation, gain | 80% | 95% | more evidence, gain | 80% | 95% |
|---|---|---|---|---|---|---|---|
| tabpfn | 0.534 | -0.081 | -0.098 to -0.065 | -0.108 to -0.057 | -0.065 | -0.083 to -0.049 | -0.094 to -0.041 |
| gbm | 0.611 | -0.007 | -0.033 to +0.029 | -0.046 to +0.052 | +0.009 | -0.016 to +0.042 | -0.028 to +0.065 |
| operon | 0.631 | +0.015 | +0.007 to +0.024 | +0.002 to +0.029 | +0.030 | +0.016 to +0.048 | +0.009 to +0.059 |
| pysr | 0.654 | +0.039 | +0.028 to +0.050 | +0.022 to +0.057 | +0.053 | +0.038 to +0.072 | +0.031 to +0.083 |
| ridge | 0.664 | +0.047 | +0.019 to +0.082 | +0.006 to +0.105 | +0.061 | +0.039 to +0.094 | +0.030 to +0.117 |
| lasso | 0.663 | +0.046 | +0.019 to +0.081 | +0.006 to +0.103 | +0.061 | +0.038 to +0.093 | +0.029 to +0.115 |
| linear | 0.667 | +0.049 | +0.023 to +0.084 | +0.011 to +0.107 | +0.064 | +0.041 to +0.097 | +0.032 to +0.120 |
| boom | 0.676 | +0.058 | +0.033 to +0.092 | +0.022 to +0.114 | +0.073 | +0.050 to +0.106 | +0.040 to +0.128 |
| susier | 0.690 | +0.072 | +0.048 to +0.105 | +0.037 to +0.127 | +0.088 | +0.063 to +0.120 | +0.053 to +0.141 |

### all 103, squared error: equation 0.548, more evidence 0.527

| over | its error | equation, gain | 80% | 95% | more evidence, gain | 80% | 95% |
|---|---|---|---|---|---|---|---|
| tabpfn | 0.431 | -0.116 | -0.136 to -0.098 | -0.147 to -0.089 | -0.095 | -0.117 to -0.075 | -0.129 to -0.065 |
| gbm | 0.516 | -0.032 | -0.054 to -0.009 | -0.065 to +0.004 | -0.011 | -0.034 to +0.013 | -0.046 to +0.026 |
| operon | 0.542 | -0.005 | -0.026 to +0.013 | -0.040 to +0.023 | +0.015 | -0.008 to +0.037 | -0.023 to +0.050 |
| pysr | 0.556 | +0.008 | -0.009 to +0.025 | -0.018 to +0.034 | +0.029 | +0.009 to +0.049 | -0.002 to +0.061 |
| ridge | 0.574 | +0.026 | +0.003 to +0.051 | -0.009 to +0.066 | +0.046 | +0.026 to +0.069 | +0.016 to +0.084 |
| lasso | 0.570 | +0.022 | -0.000 to +0.047 | -0.011 to +0.062 | +0.043 | +0.023 to +0.066 | +0.013 to +0.080 |
| linear | 0.586 | +0.037 | +0.017 to +0.061 | +0.007 to +0.076 | +0.058 | +0.039 to +0.081 | +0.029 to +0.095 |
| boom | 0.585 | +0.037 | +0.016 to +0.061 | +0.004 to +0.076 | +0.058 | +0.039 to +0.080 | +0.029 to +0.094 |
| susier | 0.596 | +0.047 | +0.027 to +0.071 | +0.016 to +0.086 | +0.068 | +0.048 to +0.092 | +0.038 to +0.106 |

### all 103, absolute error: equation 0.654, more evidence 0.643

| over | its error | equation, gain | 80% | 95% | more evidence, gain | 80% | 95% |
|---|---|---|---|---|---|---|---|
| tabpfn | 0.568 | -0.085 | -0.099 to -0.074 | -0.107 to -0.069 | -0.075 | -0.088 to -0.063 | -0.097 to -0.057 |
| gbm | 0.654 | -0.000 | -0.016 to +0.017 | -0.024 to +0.028 | +0.011 | -0.005 to +0.028 | -0.014 to +0.038 |
| operon | 0.669 | +0.016 | +0.002 to +0.029 | -0.008 to +0.037 | +0.027 | +0.011 to +0.041 | +0.001 to +0.050 |
| pysr | 0.688 | +0.034 | +0.024 to +0.046 | +0.018 to +0.054 | +0.045 | +0.034 to +0.058 | +0.028 to +0.067 |
| ridge | 0.724 | +0.070 | +0.050 to +0.093 | +0.040 to +0.106 | +0.080 | +0.062 to +0.102 | +0.053 to +0.116 |
| lasso | 0.724 | +0.069 | +0.049 to +0.093 | +0.040 to +0.106 | +0.080 | +0.062 to +0.102 | +0.053 to +0.115 |
| linear | 0.726 | +0.071 | +0.051 to +0.094 | +0.042 to +0.107 | +0.082 | +0.064 to +0.103 | +0.055 to +0.117 |
| boom | 0.729 | +0.074 | +0.055 to +0.096 | +0.046 to +0.110 | +0.085 | +0.067 to +0.106 | +0.058 to +0.120 |
| susier | 0.738 | +0.083 | +0.065 to +0.105 | +0.056 to +0.119 | +0.094 | +0.076 to +0.116 | +0.067 to +0.129 |

### Cells, 64 new: mean squared error, described

| cell | n | equation | more evidence | tabpfn | gbm | operon | pysr | ridge | lasso |
|---|---|---|---|---|---|---|---|---|---|
| wide | 4 | 0.578 | 0.443 | 0.422 | 0.512 | 0.648 | 0.659 | 0.425 | 0.402 |
| not wide | 60 | 0.592 | 0.579 | 0.464 | 0.552 | 0.562 | 0.575 | 0.637 | 0.632 |
| sparse | 16 | 0.431 | 0.430 | 0.337 | 0.434 | 0.440 | 0.443 | 0.523 | 0.505 |
| dense | 12 | 0.581 | 0.505 | 0.494 | 0.590 | 0.564 | 0.595 | 0.503 | 0.514 |
| unclear | 23 | 0.565 | 0.546 | 0.378 | 0.478 | 0.507 | 0.517 | 0.548 | 0.545 |
| nls | 13 | 0.842 | 0.847 | 0.732 | 0.780 | 0.834 | 0.849 | 0.994 | 0.981 |
| linear | 12 | 0.490 | 0.402 | 0.437 | 0.540 | 0.520 | 0.513 | 0.397 | 0.404 |
| mixed | 28 | 0.454 | 0.447 | 0.334 | 0.414 | 0.431 | 0.439 | 0.484 | 0.479 |
| nonlinear | 17 | 0.722 | 0.724 | 0.473 | 0.593 | 0.649 | 0.690 | 0.866 | 0.852 |
| no signal | 7 | 0.994 | 0.980 | 0.985 | 1.000 | 0.995 | 0.998 | 0.985 | 0.968 |

### Cells, all 103: mean squared error, described

| cell | n | equation | more evidence | tabpfn | gbm | operon | pysr | ridge | lasso |
|---|---|---|---|---|---|---|---|---|---|
| wide | 15 | 0.527 | 0.436 | 0.387 | 0.505 | 0.580 | 0.613 | 0.414 | 0.414 |
| not wide | 88 | 0.551 | 0.542 | 0.439 | 0.518 | 0.535 | 0.546 | 0.601 | 0.597 |
| sparse | 26 | 0.377 | 0.377 | 0.309 | 0.417 | 0.388 | 0.405 | 0.478 | 0.462 |
| dense | 27 | 0.498 | 0.425 | 0.399 | 0.457 | 0.517 | 0.537 | 0.450 | 0.455 |
| unclear | 33 | 0.555 | 0.547 | 0.377 | 0.491 | 0.519 | 0.523 | 0.535 | 0.537 |
| nls | 17 | 0.872 | 0.878 | 0.775 | 0.810 | 0.861 | 0.878 | 0.995 | 0.985 |
| linear | 24 | 0.411 | 0.337 | 0.366 | 0.475 | 0.449 | 0.462 | 0.335 | 0.338 |
| mixed | 49 | 0.456 | 0.449 | 0.338 | 0.417 | 0.452 | 0.457 | 0.486 | 0.484 |
| nonlinear | 21 | 0.726 | 0.729 | 0.487 | 0.588 | 0.663 | 0.704 | 0.874 | 0.863 |
| no signal | 9 | 0.995 | 0.985 | 0.984 | 1.000 | 0.996 | 0.998 | 0.988 | 0.975 |

### Equation worst against ridge, 64 new

| set | kind | equation | ridge | folds worse by > .01 | share of the summed loss made by the worst fold's largest row | without that row, equation - ridge |
|---|---|---|---|---|---|---|
| kc1-numeric | linear | 1.08 | 0.522 | 2 of 5 | 57% | +0.243 |
| baseball-hitter | mixed | 1.32e+04 | 0.628 | 1 of 5 | 100% | -0.203 |
| perfume-prices-europe-2026-10 | linear | 0.463 | 0.225 | 2 of 5 | 8% | +0.220 |
| CSM | mixed | 0.71 | 0.472 | 4 of 5 | 27% | +0.174 |
| Lisbon-House-Prices | mixed | 0.504 | 0.324 | 2 of 5 | 77% | +0.041 |
| benzo32 | linear | 0.833 | 0.663 | 5 of 5 | 10% | +0.153 |
| ASP-POTASSCO-regression | nonlinear | 1.42 | 0.831 | 5 of 5 | 5% | +0.558 |
| analcatdata_chlamydia | nonlinear | 1.05 | 0.865 | 2 of 5 | 60% | +0.073 |
| Allstate_Claims_Severity | mixed | 0.636 | 0.522 | 4 of 5 | 6% | +0.106 |
| auto93 | linear | 0.404 | 0.31 | 3 of 5 | 43% | +0.054 |
| Nintendo3DS-Games | mixed | 0.709 | 0.62 | 4 of 5 | 18% | +0.073 |
| Diabetes(scikit-learn) | linear | 0.576 | 0.503 | 3 of 5 | 5% | +0.069 |

### Length, tokens, median over folds then sets

| sets | ours | Operon | PySR | ours shorter than Operon | than PySR |
|---|---|---|---|---|---|
| 64 new | 20 | 26 | 16 | 70% | 20% |
| 39 older | 23 | 29 | 15 | 54% | 10% |

## Refit with normal noise only: plan, written before the run (real_normal.py)

Only the folds of the 64 new sets where our fit chose lognormal, refitted with normal noise at the half budget each noise model gets now (.46 x 120 reference seconds), a331ec8. Nothing else is refitted, nothing tuned.
- Mark: if normal noise has the lower SQUARED error by .01 or more on these sets (median over sets, 80% interval above 0), the choice of noise by evidence costs squared error, and which error the package serves is a decision for the owner. If not, the loss is in the equations.
- Beside it, no mark: absolute error on the same folds; the share of the squared error that one row per fold makes, and whether that row is predicted too high.
- The groups were formed after the comparison was seen, so the result is a lead. A change of the noise rule would need fresh sets. The stored rows come from other hosts than the refits.

## All real runs in one file

results/real_runs.csv (`real_csv.py`): 113 sets, 5 folds, 16 methods, 9,040 rows, measured and simulated marked; columns explained at the top of real_csv.py. Made again after every new batch. Our equations are evaluated from their text and give the stored predictions to 1e-6 relative.

### Result (139 fits, all finished)

139 folds refitted, 31 sets

| error | as now | normal noise in those folds | Operon | PySR | gain of normal | 80% | 95% |
|---|---|---|---|---|---|---|---|
| squared | 0.611 | 0.541 | 0.546 | 0.555 | +0.066 | +0.028 to +0.117 | +0.009 to +0.152 |
| absolute | 0.673 | 0.665 | 0.685 | 0.696 | +0.003 | -0.015 to +0.035 | -0.023 to +0.061 |

largest row's share of a fold's squared error, median (90% point): lognormal 21% (57%), normal 19% (55%); that row predicted too high in 19% of the lognormal folds
folds that lose more than .01 to Operon: 66 of 139; one row makes at least half of the loss in 36, and there the prediction is too high in 8; share of the worst row, median 53%; folds where removing one row turns the loss into none: 9

| set | folds | squared: now | normal | Operon | absolute: now | normal | Operon |
|---|---|---|---|---|---|---|---|
| analcatdata_chlamydia | 5 | 1.05 | 0.117 | 0.123 | 0.999 | 0.387 | 0.365 |
| SGEMM_GPU_kernel_performance | 5 | 0.584 | 0.101 | 0.112 | 0.518 | 0.403 | 0.432 |
| ASP-POTASSCO-regression | 5 | 1.42 | 0.737 | 0.804 | 0.969 | 0.912 | 0.966 |
| baseball-pitcher | 5 | 0.68 | 0.427 | 0.497 | 0.605 | 0.52 | 0.57 |
| Lisbon-House-Prices | 5 | 0.504 | 0.265 | 156 | 0.443 | 0.446 | 1.73 |
| 1000-Cameras-Dataset | 5 | 0.738 | 0.523 | 0.505 | 0.905 | 0.973 | 0.982 |
| diamonds | 5 | 0.191 | 0.0726 | 0.0844 | 0.192 | 0.185 | 0.188 |
| compare_ac_us_air_conditioners_heat_pumps_2026 | 5 | 0.349 | 0.238 | 0.273 | 0.499 | 0.525 | 0.516 |
| SoilKsatDB | 5 | 0.828 | 0.734 | 552 | 0.702 | 0.75 | 2.02 |
| Riga-real-estate-dataset | 5 | 0.25 | 0.188 | 0.19 | 0.308 | 0.299 | 0.298 |
| munich-rent-index-1999 | 5 | 0.511 | 0.483 | 0.496 | 0.699 | 0.69 | 0.7 |
| Diabetes(scikit-learn) | 1 | 0.576 | 0.549 | 0.553 | 0.738 | 0.722 | 0.724 |
| boston | 2 | 0.208 | 0.189 | 0.201 | 0.409 | 0.407 | 0.411 |
| Allstate_Claims_Severity | 5 | 0.636 | 0.617 | 0.674 | 0.755 | 0.794 | 0.821 |
| fps_benchmark | 5 | 0.736 | 0.719 | 0.728 | 0.842 | 0.832 | 0.841 |
| baskball | 2 | 0.718 | 0.703 | 0.625 | 0.84 | 0.84 | 0.797 |
| employee_salaries | 5 | 0.663 | 0.649 | 0.65 | 0.723 | 0.731 | 0.733 |
| auto93 | 5 | 0.404 | 0.391 | 0.541 | 0.56 | 0.575 | 0.701 |
| basildon-house-prices-2025 | 5 | 0.366 | 0.354 | 0.364 | 0.578 | 0.579 | 0.581 |
| fishcatch | 1 | 0.061 | 0.0584 | 0.0337 | 0.143 | 0.142 | 0.13 |
| quake | 5 | 1 | 1 | 0.996 | 1.06 | 1.06 | 1.05 |
| baseball-hitter | 5 | 1.32e+04 | 2.43e+04 | 0.378 | 10.1 | 13.6 | 0.547 |
| cholesterol | 4 | 1 | 1 | 1.12 | 0.998 | 1 | 1.04 |
| humans_numeric | 5 | 1.26 | 1 | 5.32 | 1.04 | 1.2 | 1.66 |
| yprop_4_1 | 5 | 0.972 | 0.972 | 0.983 | 1.04 | 1.05 | 1.06 |
| Minneapolis-Air-Quality-Survey | 5 | 0.989 | 1.37 | 1.29 | 0.881 | 1.4 | 1.38 |
| ucs_scm_mt | 4 | 0.0835 | 0.136 | 0.115 | 0.283 | 0.35 | 0.338 |
| video_transcoding | 5 | 0.0941 | 0.156 | 0.0895 | 0.283 | 0.404 | 0.342 |
| avocado_sales | 5 | 0.424 | 0.518 | 0.52 | 0.612 | 0.661 | 0.696 |
| bengaluru_real_estate_price | 5 | 0.67 | 0.887 | 20.2 | 0.613 | 0.725 | 0.888 |
| CSM | 5 | 0.71 | 1.31 | 0.396 | 0.749 | 0.765 | 0.657 |

- **Mark met: choosing the noise by evidence costs squared error on these sets.** .611 -> .541 with normal noise (+.066, 80% +.028 to +.117, 95% +.009 to +.152); better by more than .01 on 19 of 31 sets, worse on 6.
- It rests partly on few sets: without the largest gain (chlamydia) +.042 (80% +.012 to +.075), without the two largest (and SGEMM) +.028 (+.001 to +.055), without three +.019 (-.007 to +.044).
- Absolute error: no clear difference (+.003, 80% -.015 to +.035).
- With normal noise we are level with Operon on these sets (+.006, 80% -.042 to +.049). On all 64 with normal noise throughout: .557, against Operon +.011 (80% -.016 to +.036), boosting -.008, TabPFN -.094: this removes the deficit to Operon, not the one to TabPFN.
- One row: the largest row makes 21% of a fold's squared error (median), with normal noise 19%, so the choice of noise does not change that. It is not exp blowing up: the largest row is predicted too LOW in 81% of the lognormal folds. The exception is baseball-hitter (one row far too high, with normal noise too).
- Limits: the group was formed after the comparison; the refits ran on another host whose factor fell from 1.81 to 1.40, so late refits got up to 29% more work than planned, which favours normal noise. A lead, not a reason to change the rule; that needs fresh sets.

## The same question on the 39 older measured sets: plan, written before the run (real_normal_old.py)

The 84 folds on 19 older sets where the stored fit chose lognormal. One fit gives both answers (normal noise on half the budget, then lognormal; `now` = the one with the higher evidence), so host, time and data are the same and nothing needs correcting for speed. Folds that chose normal stay as stored in both columns.
- Mark: normal noise lowers the SQUARED error by .01 or more (median over the 19 sets) with the 80% interval above 0. Beside it: absolute error, and both without the two sets that move most.
- These are development sets we have looked at often, but not for this question, and not used to form the groups of the test above.
- Not met: the lead of the new sets is not confirmed. Met: still no change of the rule; the owner decides, after the harm is measured on laws where lognormal noise is true.

### Result on the 39 older measured sets (84 fits on 19 sets, all finished)

84 folds, 19 sets; lognormal chosen again in 84

| error | sets | now | normal | Operon | PySR | stored | gain of normal | 80% | 95% |
|---|---|---|---|---|---|---|---|---|---|
| squared | all | 0.421 | 0.430 | 0.441 | 0.450 | 0.420 | -0.007 | -0.034 to +0.012 | -0.054 to +0.023 |
| squared | without the two that move most (ames_housing, nutrimouse) | 0.384 | 0.384 | | | | +0.000 | -0.012 to +0.012 | -0.020 to +0.020 |
| absolute | all | 0.542 | 0.551 | 0.560 | 0.586 | 0.541 | -0.009 | -0.018 to -0.001 | -0.024 to +0.004 |
| absolute | without the two that move most (ctr23_airfoil_self_noise, ctr23_abalone) | 0.545 | 0.552 | | | | -0.007 | -0.013 to -0.002 | -0.017 to +0.001 |

normal better by > .01: 6, worse: 4

| set | folds | squared: now | normal | absolute: now | normal |
|---|---|---|---|---|---|
| nutrimouse | 5 | 1.03 | 0.866 | 1.07 | 1.24 |
| ctr23_abalone | 5 | 0.544 | 0.438 | 0.699 | 0.647 |
| ctr23_california_housing | 5 | 0.314 | 0.271 | 0.486 | 0.479 |
| ctr23_concrete_compressive_strength | 4 | 0.141 | 0.121 | 0.345 | 0.328 |
| QSAR-TID-10811 | 5 | 0.596 | 0.579 | 0.757 | 0.756 |
| uci_yacht | 5 | 0.0156 | 0.00434 | 0.0932 | 0.062 |
| uci_auto_mpg | 5 | 0.14 | 0.136 | 0.316 | 0.317 |
| QSAR-TID-8 | 1 | 0.631 | 0.628 | 0.848 | 0.845 |
| tecator | 4 | 0.0126 | 0.00972 | 0.0893 | 0.0919 |
| analcatdata_olympic2000 | 5 | 0.101 | 0.0991 | 0.331 | 0.363 |
| plasma_retinol | 5 | 1.03 | 1 | 1 | 1.02 |
| ctr23_white_wine | 2 | 0.716 | 0.718 | 0.916 | 0.914 |
| Mercedes_Benz_Greener_Manufacturing | 5 | 0.412 | 0.414 | 0.531 | 0.543 |
| mu284 | 5 | 0.0298 | 0.0344 | 0.117 | 0.13 |
| HousePrices | 5 | 0.355 | 0.362 | 0.566 | 0.576 |
| visualizing_soil | 5 | 0.527 | 0.571 | 0.651 | 0.693 |
| wheat_quality | 5 | 0.857 | 0.905 | 0.896 | 0.946 |
| ctr23_airfoil_self_noise | 4 | 0.13 | 0.23 | 0.334 | 0.436 |
| ames_housing | 4 | 0.469 | 0.774 | 0.319 | 0.338 |

- **Mark not met: the lead of the new sets is not confirmed.** Normal noise changes the squared error by -.007 (gain; 80% -.034 to +.012), and by .000 without the two sets that move most. Better by more than .01 on 6 sets, worse on 4.
- Absolute error is slightly worse with normal noise (-.009, 80% -.018 to -.001), below the amount of .01.
- Two single causes, both known: ames_housing (.47 -> .77) turns on its one oversized house; airfoil (.13 -> .23) on normal noise falls to the first stage where no kept state is proven finite. Seen after the result, so they do not change the reading.
- Together: a gain of .066 on 31 new sets, carried by a few large ones, and none on 19 older ones. The two results are not pooled into a verdict here, because the new groups were formed after the comparison and these were not.
- The lognormal choice itself is stable: the refit chose it again in 84 of 84 folds.
