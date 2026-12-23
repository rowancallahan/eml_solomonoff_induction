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
