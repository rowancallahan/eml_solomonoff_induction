# All kinds of methods on the 47 real development sets, by cell

`real_table.py all`; five folds, common scale (training mean = 1, capped at 1 per set). ours: the equation of a331ec8; dense_or: more evidence (dense state with normal noise). **37 sets are measured, 10 simulated** (`SIM` in real_table.py); statements about real data use the measured ones. operon_mdl and pysr_pick are the best picks of theirs on these same sets, which favours them. Leukemia lasso: folds 1-4 rerun with a longer limit. The two added wide sets and TabPFN follow.

### 47 sets

| method | error | sets worse than the mean | gain of ours over it: median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|
| dense_or | 0.397 | 3 | -0.018 | -0.040 to -0.004 | -0.032 to -0.008 | 0.00 | BEHIND |
| gbm | 0.402 | 3 | -0.016 | -0.056 to +0.038 | -0.042 to +0.017 | 0.15 | open |
| ours | 0.416 | 3 |  | | | |  |
| operon_mdl | 0.435 | 4 | +0.017 | +0.001 to +0.040 | +0.007 to +0.031 | 0.81 | ahead, amount open |
| pysr_pick | 0.458 | 4 | +0.041 | +0.015 to +0.077 | +0.024 to +0.062 | 0.99 | ahead by the amount |
| operon_length | 0.466 | 5 | +0.046 | +0.014 to +0.107 | +0.023 to +0.081 | 0.99 | ahead by the amount |
| ridge | 0.482 | 2 | +0.064 | +0.012 to +0.125 | +0.030 to +0.102 | 0.98 | ahead by the amount |
| dense | 0.486 | 3 | +0.069 | +0.015 to +0.129 | +0.033 to +0.107 | 0.98 | ahead by the amount |
| lasso | 0.487 | 3 | +0.069 | +0.018 to +0.128 | +0.035 to +0.106 | 0.99 | ahead by the amount |
| operon_bic | 0.490 | 9 | +0.071 | +0.031 to +0.135 | +0.043 to +0.109 | 1.00 | ahead by the amount |
| linear | 0.492 | 2 | +0.075 | +0.028 to +0.131 | +0.043 to +0.110 | 1.00 | ahead by the amount |
| boom_all | 0.498 | 1 | +0.080 | +0.034 to +0.136 | +0.049 to +0.115 | 1.00 | ahead by the amount |
| susier_all | 0.529 | 2 | +0.110 | +0.057 to +0.182 | +0.074 to +0.153 | 1.00 | ahead by the amount |
| pysr | 0.533 | 4 | +0.114 | +0.079 to +0.165 | +0.090 to +0.145 | 1.00 | ahead by the amount |
| boom | 0.556 | 2 | +0.137 | +0.082 to +0.213 | +0.099 to +0.183 | 1.00 | ahead by the amount |
| susier | 0.562 | 2 | +0.143 | +0.086 to +0.219 | +0.105 to +0.190 | 1.00 | ahead by the amount |

### Mean error by cell (sets)

| method | wide, sparse (1) | wide, dense (5) | wide, unclear (3) | not wide, sparse (11) | not wide, dense (15) | not wide, unclear (7) | not wide, nls (5) |
|---|---|---|---|---|---|---|---|
| dense_or | 0.412 | 0.373 | 0.430 | 0.206 | 0.272 | 0.558 | 0.972 |
| gbm | 0.498 | 0.394 | 0.482 | 0.296 | 0.260 | 0.459 | 0.926 |
| ours | 0.412 | 0.560 | 0.416 | 0.204 | 0.281 | 0.549 | 0.962 |
| operon_mdl | 0.410 | 0.660 | 0.402 | 0.216 | 0.295 | 0.570 | 0.945 |
| pysr_pick | 0.419 | 0.693 | 0.470 | 0.244 | 0.333 | 0.533 | 0.969 |
| operon_length | 0.452 | 0.637 | 0.479 | 0.312 | 0.290 | 0.627 | 0.931 |
| ridge | 0.463 | 0.363 | 0.335 | 0.380 | 0.381 | 0.641 | 0.994 |
| dense | 0.463 | 0.373 | 0.341 | 0.381 | 0.394 | 0.632 | 0.994 |
| lasso | 0.426 | 0.369 | 0.396 | 0.376 | 0.391 | 0.637 | 0.992 |
| operon_bic | 0.494 | 0.644 | 0.480 | 0.348 | 0.287 | 0.724 | 0.940 |
| linear | 0.425 | 0.401 | 0.431 | 0.378 | 0.382 | 0.648 | 0.999 |
| boom_all | 0.424 | 0.476 | 0.379 | 0.377 | 0.386 | 0.648 | 0.999 |
| susier_all | 0.420 | 0.547 | 0.426 | 0.373 | 0.453 | 0.647 | 0.996 |
| pysr | 0.570 | 0.746 | 0.681 | 0.288 | 0.414 | 0.643 | 0.966 |
| boom | 0.695 | 0.583 | 0.985 | 0.377 | 0.391 | 0.653 | 0.999 |
| susier | 0.478 | 0.647 | 0.752 | 0.373 | 0.454 | 0.651 | 0.996 |

### Gain of the equation (ours) and of more evidence (dense_or) over the others

| sets | ours | other | median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|
| - | all: ours 0.416 | all: dense_or 0.397 | measured: ours 0.472 | measured: dense_or 0.447 | measured, wide: ours 0.496 | measured, wide: dense_or 0.396 | measured, not wide: ours 0.464 | measured, not wide: dense_or 0.463 | simulated: ours 0.211 | simulated: dense_or 0.213 |
| all (47) | ours | ridge | +0.064 | +0.012 to +0.125 | +0.030 to +0.102 | 0.98 | ahead by the amount |
| all (47) | ours | lasso | +0.069 | +0.018 to +0.128 | +0.035 to +0.106 | 0.99 | ahead by the amount |
| all (47) | ours | gbm | -0.016 | -0.056 to +0.038 | -0.042 to +0.017 | 0.15 | open |
| all (47) | ours | operon_mdl | +0.017 | +0.001 to +0.040 | +0.007 to +0.031 | 0.81 | ahead, amount open |
| all (47) | ours | pysr_pick | +0.041 | +0.015 to +0.077 | +0.024 to +0.062 | 0.99 | ahead by the amount |
| all (47) | dense_or | ridge | +0.083 | +0.038 to +0.139 | +0.053 to +0.118 | 1.00 | ahead by the amount |
| all (47) | dense_or | lasso | +0.088 | +0.045 to +0.143 | +0.059 to +0.122 | 1.00 | ahead by the amount |
| all (47) | dense_or | gbm | +0.003 | -0.034 to +0.055 | -0.021 to +0.034 | 0.37 | open |
| all (47) | dense_or | operon_mdl | +0.035 | +0.011 to +0.076 | +0.019 to +0.059 | 0.98 | ahead by the amount |
| all (47) | dense_or | pysr_pick | +0.060 | +0.028 to +0.104 | +0.038 to +0.087 | 1.00 | ahead by the amount |
| measured (37) | ours | ridge | +0.013 | -0.037 to +0.067 | -0.019 to +0.048 | 0.55 | open |
| measured (37) | ours | lasso | +0.016 | -0.031 to +0.069 | -0.015 to +0.050 | 0.60 | open |
| measured (37) | ours | gbm | -0.031 | -0.079 to +0.038 | -0.063 to +0.010 | 0.10 | open |
| measured (37) | ours | operon_mdl | +0.021 | +0.001 to +0.050 | +0.008 to +0.038 | 0.86 | ahead, amount open |
| measured (37) | ours | pysr_pick | +0.035 | +0.007 to +0.071 | +0.017 to +0.057 | 0.96 | ahead by the amount |
| measured (37) | dense_or | ridge | +0.038 | -0.003 to +0.085 | +0.012 to +0.068 | 0.91 | ahead by the amount |
| measured (37) | dense_or | lasso | +0.041 | +0.004 to +0.087 | +0.016 to +0.070 | 0.95 | ahead by the amount |
| measured (37) | dense_or | gbm | -0.005 | -0.052 to +0.061 | -0.036 to +0.033 | 0.29 | open |
| measured (37) | dense_or | operon_mdl | +0.045 | +0.015 to +0.095 | +0.024 to +0.074 | 0.99 | ahead by the amount |
| measured (37) | dense_or | pysr_pick | +0.059 | +0.024 to +0.108 | +0.036 to +0.089 | 1.00 | ahead by the amount |
| measured, wide (9) | ours | ridge | -0.132 | -0.206 to -0.047 | -0.182 to -0.076 | 0.00 | BEHIND |
| measured, wide (9) | ours | lasso | -0.113 | -0.177 to -0.038 | -0.156 to -0.063 | 0.00 | BEHIND |
| measured, wide (9) | ours | gbm | -0.061 | -0.141 to +0.021 | -0.115 to -0.006 | 0.05 | BEHIND |
| measured, wide (9) | ours | operon_mdl | +0.046 | -0.014 to +0.142 | +0.006 to +0.103 | 0.87 | ahead, amount open |
| measured, wide (9) | ours | pysr_pick | +0.088 | +0.039 to +0.172 | +0.053 to +0.138 | 1.00 | ahead by the amount |
| measured, wide (9) | dense_or | ridge | -0.023 | -0.114 to +0.011 | -0.076 to +0.001 | 0.03 | open |
| measured, wide (9) | dense_or | lasso | -0.009 | -0.057 to +0.015 | -0.037 to +0.009 | 0.08 | open |
| measured, wide (9) | dense_or | gbm | +0.040 | -0.008 to +0.076 | +0.009 to +0.066 | 0.89 | ahead, amount open |
| measured, wide (9) | dense_or | operon_mdl | +0.143 | +0.042 to +0.298 | +0.071 to +0.237 | 1.00 | ahead by the amount |
| measured, wide (9) | dense_or | pysr_pick | +0.190 | +0.096 to +0.303 | +0.126 to +0.261 | 1.00 | ahead by the amount |
| measured, not wide (28) | ours | ridge | +0.059 | +0.012 to +0.115 | +0.028 to +0.095 | 0.98 | ahead by the amount |
| measured, not wide (28) | ours | lasso | +0.057 | +0.009 to +0.114 | +0.025 to +0.093 | 0.97 | ahead by the amount |
| measured, not wide (28) | ours | gbm | -0.022 | -0.077 to +0.066 | -0.058 to +0.029 | 0.20 | open |
| measured, not wide (28) | ours | operon_mdl | +0.013 | -0.004 to +0.032 | +0.002 to +0.025 | 0.64 | ahead, amount open |
| measured, not wide (28) | ours | pysr_pick | +0.017 | -0.012 to +0.054 | -0.001 to +0.038 | 0.69 | open |
| measured, not wide (28) | dense_or | ridge | +0.060 | +0.016 to +0.115 | +0.030 to +0.095 | 0.99 | ahead by the amount |
| measured, not wide (28) | dense_or | lasso | +0.058 | +0.012 to +0.114 | +0.028 to +0.093 | 0.98 | ahead by the amount |
| measured, not wide (28) | dense_or | gbm | -0.020 | -0.076 to +0.067 | -0.058 to +0.031 | 0.21 | open |
| measured, not wide (28) | dense_or | operon_mdl | +0.014 | -0.005 to +0.036 | +0.002 to +0.028 | 0.66 | ahead, amount open |
| measured, not wide (28) | dense_or | pysr_pick | +0.018 | -0.008 to +0.054 | +0.002 to +0.038 | 0.73 | ahead, amount open |
| simulated (10) | ours | ridge | +0.249 | +0.152 to +0.394 | +0.182 to +0.338 | 1.00 | ahead by the amount |
| simulated (10) | ours | lasso | +0.262 | +0.167 to +0.398 | +0.197 to +0.345 | 1.00 | ahead by the amount |
| simulated (10) | ours | gbm | +0.038 | +0.017 to +0.058 | +0.024 to +0.051 | 1.00 | ahead by the amount |
| simulated (10) | ours | operon_mdl | +0.003 | -0.009 to +0.016 | -0.004 to +0.010 | 0.11 | open |
| simulated (10) | ours | pysr_pick | +0.054 | +0.015 to +0.170 | +0.023 to +0.121 | 0.99 | ahead by the amount |
| simulated (10) | dense_or | ridge | +0.247 | +0.148 to +0.392 | +0.178 to +0.336 | 1.00 | ahead by the amount |
| simulated (10) | dense_or | lasso | +0.260 | +0.162 to +0.397 | +0.194 to +0.344 | 1.00 | ahead by the amount |
| simulated (10) | dense_or | gbm | +0.036 | +0.016 to +0.054 | +0.023 to +0.048 | 0.99 | ahead by the amount |
| simulated (10) | dense_or | operon_mdl | +0.000 | -0.010 to +0.014 | -0.006 to +0.008 | 0.06 | equal |
| simulated (10) | dense_or | pysr_pick | +0.052 | +0.013 to +0.169 | +0.021 to +0.119 | 0.99 | ahead by the amount |

### Every set (error; dense wins n of 5 folds)

| set | cell | dense wins | ours | dense_or | dense | operon_length | operon_bic | operon_mdl | pysr | pysr_pick | lasso | ridge | linear | gbm | boom | boom_all | susier | susier_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Acute_Myeloid_Leukemia | wide, dense | 5 | 0.431 | 0.266 | 0.266 | 0.541 | 0.534 | 0.553 | 0.732 | 0.593 | 0.303 | 0.261 | 0.266 | 0.375 | 0.483 | 0.427 | 0.488 | 0.478 |
| QSAR-TID-10811 | wide, dense | 5 | 0.596 | 0.425 | 0.425 | 0.626 | 0.629 | 0.676 | 0.837 | 0.678 | 0.424 | 0.409 | 0.425 | 0.349 | 0.61 | 0.574 | 0.644 | 0.639 |
| QSAR-TID-8 | wide, dense | 5 | 0.631 | 0.485 | 0.485 | 0.686 | 0.682 | 0.702 | 0.886 | 0.711 | 0.48 | 0.45 | 0.485 | 0.413 | 0.654 | 0.586 | 0.695 | 0.675 |
| pollution | wide, dense | 5 | 0.653 | 0.379 | 0.379 | 0.987 | 2.13 | 1.04 | 0.637 | 0.646 | 0.392 | 0.386 | 0.49 | 0.488 | 0.59 | 0.476 | 0.511 | 0.466 |
| riboflavin | wide, dense | 5 | 0.488 | 0.309 | 0.309 | 0.346 | 0.377 | 0.37 | 0.637 | 0.838 | 0.246 | 0.31 | 0.34 | 0.343 | 0.575 | 0.319 | 0.898 | 0.474 |
| Mercedes_Benz_Greener_Manufacturing | wide, sparse | 0 | 0.412 | 0.412 | 0.463 | 0.452 | 0.494 | 0.41 | 0.57 | 0.419 | 0.426 | 0.463 | 0.425 | 0.498 | 0.695 | 0.424 | 0.478 | 0.42 |
| cellulose | wide, unclear | 4 | 0.236 | 0.278 | 0.286 | 0.435 | 0.438 | 0.204 | 16.6 | 0.375 | 0.295 | 0.271 | 0.255 | 0.377 | 1 | 0.214 | 1 | 0.385 |
| nutrimouse | wide, unclear | 0 | 1.03 | 1.03 | 0.691 | 2.32e+04 | 24.4 | 2e+04 | 3.39 | 3.17 | 0.841 | 0.686 | 0.992 | 1 | 0.954 | 0.868 | 1 | 0.838 |
| tecator | wide, unclear | 0 | 0.0126 | 0.0126 | 0.0461 | 0.00253 | 0.00246 | 0.00307 | 0.0432 | 0.0357 | 0.0505 | 0.0469 | 0.0461 | 0.0681 | 4.95 | 0.0545 | 0.257 | 0.0539 |
| HousePrices | dense | 1 | 0.355 | 0.358 | 0.349 | 0.368 | 0.354 | 0.404 | 0.47 | 0.408 | 0.349 | 0.348 | 0.349 | 0.404 | 0.372 | 0.369 | 0.369 | 0.363 |
| ctr23_QSAR_fish_toxicity | dense | 2 | 0.409 | 0.427 | 0.432 | 0.425 | 0.536 | 0.418 | 0.515 | 0.419 | 0.432 | 0.432 | 0.432 | 0.38 | 0.431 | 0.431 | 0.432 | 0.432 |
| ctr23_airfoil_self_noise | dense | 0 | 0.129 | 0.129 | 0.487 | 0.184 | 0.182 | 0.186 | 0.352 | 0.248 | 0.487 | 0.487 | 0.487 | 0.0693 | 0.487 | 0.487 | 0.487 | 0.487 |
| ctr23_california_housing | dense | 0 | 0.312 | 0.312 | 0.32 | 0.312 | 0.311 | 0.283 | 0.39 | 0.318 | 0.321 | 0.32 | 0.32 | 0.236 | 0.325 | 0.324 | 0.378 | 0.377 |
| ctr23_concrete_compressive_strength | dense | 0 | 0.139 | 0.139 | 0.392 | 0.162 | 0.161 | 0.165 | 0.244 | 0.191 | 0.393 | 0.391 | 0.394 | 0.0741 | 0.394 | 0.393 | 0.393 | 0.393 |
| ctr23_grid_stability | dense | 0 | 0.0656 | 0.0656 | 0.19 | 0.11 | 0.108 | 0.113 | 0.22 | 0.158 | 0.19 | 0.19 | 0.189 | 0.0881 | 0.189 | 0.189 | 0.189 | 0.189 |
| ctr23_kin8nm | dense | 0 | 0.369 | 0.369 | 0.596 | 0.334 | 0.332 | 0.332 | 0.449 | 0.356 | 0.596 | 0.596 | 0.596 | 0.346 | 0.605 | 0.601 | 0.599 | 0.599 |
| ctr23_naval_propulsion_plant | dense | 0 | 0.00144 | 0.00144 | 0.294 | 0.00275 | 0.00275 | 0.00274 | 0.539 | 0.464 | 0.247 | 0.102 | 0.101 | 0.0225 | 0.169 | 0.108 | 1 | 1 |
| ctr23_space_ga | dense | 0 | 0.302 | 0.302 | 0.431 | 0.349 | 0.348 | 0.377 | 0.58 | 0.401 | 0.43 | 0.431 | 0.436 | 0.344 | 0.437 | 0.434 | 0.507 | 0.507 |
| pmlb_1027_ESL | dense | 5 | 0.296 | 0.14 | 0.14 | 0.289 | 0.152 | 0.294 | 0.158 | 0.143 | 0.14 | 0.14 | 0.14 | 0.154 | 0.14 | 0.14 | 0.145 | 0.145 |
| pmlb_1028_SWD | dense | 5 | 0.61 | 0.608 | 0.608 | 0.605 | 0.597 | 0.647 | 0.746 | 0.624 | 0.608 | 0.607 | 0.608 | 0.599 | 0.62 | 0.619 | 0.625 | 0.623 |
| pmlb_1030_ERA | dense | 5 | 0.626 | 0.626 | 0.626 | 0.614 | 0.615 | 0.628 | 0.769 | 0.64 | 0.626 | 0.626 | 0.626 | 0.646 | 0.628 | 0.628 | 0.626 | 0.626 |
| pmlb_215_2dplanes | dense | 0 | 0.055 | 0.055 | 0.279 | 0.0546 | 0.0545 | 0.0546 | 0.0999 | 0.0705 | 0.279 | 0.279 | 0.279 | 0.066 | 0.279 | 0.279 | 0.279 | 0.279 |
| pmlb_547_no2 | dense | 5 | 0.5 | 0.5 | 0.5 | 0.496 | 0.508 | 0.482 | 0.614 | 0.503 | 0.5 | 0.5 | 0.5 | 0.391 | 0.515 | 0.515 | 0.513 | 0.511 |
| pmlb_609_fri_c0_1000_5 | dense | 0 | 0.0403 | 0.0403 | 0.273 | 0.0397 | 0.0393 | 0.0401 | 0.0589 | 0.0475 | 0.272 | 0.273 | 0.272 | 0.0822 | 0.272 | 0.272 | 0.272 | 0.272 |
| ctr23_forest_fires | nls | 0 | 4.32 | 4.32 | 1.02 | 7.41e+03 | 7.41e+03 | 7.41e+03 | 1.18 | 1.03 | 1 | 1.01 | 1 | 1.1 | 1 | 1 | 1 | 1 |
| newton_hema | nls | 0 | 1 | 1 | 1 | 0.922 | 1.19 | 0.922 | 0.992 | 1 | 1 | 1 | 1 | 0.886 | 1 | 1 | 1 | 1 |
| plasma_retinol | nls | 0 | 1.03 | 1.03 | 1.1 | 1.24 | 2.05 | 1.04 | 1.02 | 1.01 | 1.1 | 1.11 | 1.01 | 1.13 | 0.999 | 1.03 | 1.02 | 1.02 |
| pmlb_1201_BNG_breastTumor | nls | 1 | 0.923 | 0.947 | 0.979 | 0.938 | 0.941 | 0.939 | 0.947 | 0.955 | 0.978 | 0.978 | 0.996 | 1.04 | 0.998 | 0.995 | 0.988 | 0.988 |
| sensory | nls | 1 | 0.887 | 0.914 | 0.989 | 0.796 | 0.757 | 0.864 | 0.893 | 0.891 | 0.984 | 0.99 | 1.01 | 0.743 | 1.01 | 0.998 | 0.99 | 0.99 |
| analcatdata_olympic2000 | sparse | 0 | 0.101 | 0.101 | 0.104 | 0.249 | 0.452 | 0.235 | 0.119 | 0.0896 | 0.0967 | 0.109 | 0.116 | 0.619 | 0.1 | 0.106 | 0.0895 | 0.0895 |
| ctr23_cpu_activity | sparse | 0 | 0.0213 | 0.0213 | 0.303 | 0.0204 | 0.0204 | 0.0219 | 0.04 | 0.0297 | 0.301 | 0.303 | 0.301 | 0.0197 | 0.302 | 0.302 | 0.304 | 0.303 |
| ctr23_energy_efficiency | sparse | 0 | 0.00223 | 0.00223 | 0.0317 | 0.00287 | 0.00287 | 0.00296 | 0.0332 | 0.0233 | 0.0318 | 0.0317 | 0.0317 | 0.00846 | 0.0328 | 0.0324 | 0.0323 | 0.0321 |
| ctr23_pumadyn32nh | sparse | 0 | 0.315 | 0.315 | 0.827 | 0.315 | 0.317 | 0.315 | 0.315 | 0.315 | 0.81 | 0.827 | 0.808 | 0.395 | 0.808 | 0.808 | 0.809 | 0.809 |
| ctr23_red_wine | sparse | 4 | 0.635 | 0.65 | 0.652 | 0.635 | 0.621 | 0.638 | 0.757 | 0.65 | 0.653 | 0.653 | 0.652 | 0.572 | 0.666 | 0.659 | 0.653 | 0.654 |
| fiat-500 | sparse | 2 | 0.15 | 0.152 | 0.151 | 0.153 | 0.149 | 0.152 | 0.183 | 0.157 | 0.151 | 0.151 | 0.151 | 0.148 | 0.152 | 0.151 | 0.151 | 0.151 |
| mu284 | sparse | 0 | 0.0298 | 0.0298 | 0.0366 | 8.62 | 8.62 | 0.0364 | 0.432 | 0.379 | 0.0206 | 0.0275 | 0.0368 | 0.695 | 0.0202 | 0.0195 | 0.00262 | 0.00253 |
| pmlb_225_puma8NH | sparse | 0 | 0.316 | 0.316 | 0.662 | 0.319 | 0.315 | 0.318 | 0.419 | 0.314 | 0.659 | 0.662 | 0.657 | 0.379 | 0.657 | 0.657 | 0.657 | 0.657 |
| uci_auto_mpg | sparse | 0 | 0.14 | 0.14 | 0.183 | 0.229 | 0.458 | 0.158 | 0.153 | 0.152 | 0.184 | 0.183 | 0.183 | 0.127 | 0.184 | 0.184 | 0.184 | 0.184 |
| uci_yacht | sparse | 0 | 0.0156 | 0.0156 | 0.366 | 0.00266 | 0.00267 | 0.00233 | 0.005 | 0.00444 | 0.355 | 0.365 | 0.352 | 0.0666 | 0.352 | 0.352 | 0.352 | 0.352 |
| visualizing_soil | sparse | 0 | 0.52 | 0.52 | 0.87 | 0.501 | 0.486 | 0.492 | 0.708 | 0.567 | 0.869 | 0.87 | 0.871 | 0.222 | 0.871 | 0.871 | 0.871 | 0.869 |
| ames_housing | unclear | 0 | 0.469 | 0.469 | 0.206 | 0.659 | 0.663 | 0.597 | 0.466 | 0.282 | 0.215 | 0.25 | 0.27 | 0.107 | 0.226 | 0.223 | 0.225 | 0.225 |
| ctr23_abalone | unclear | 0 | 0.544 | 0.544 | 0.472 | 0.439 | 5.2 | 0.44 | 0.569 | 0.451 | 0.472 | 0.473 | 0.472 | 0.505 | 0.48 | 0.479 | 0.483 | 0.482 |
| ctr23_physiochemical_protein | unclear | 4 | 0.674 | 0.72 | 0.728 | 0.705 | 0.665 | 0.723 | 0.865 | 0.726 | 0.732 | 0.731 | 0.737 | 0.615 | 0.74 | 0.736 | 0.736 | 0.736 |
| ctr23_white_wine | unclear | 2 | 0.715 | 0.728 | 0.73 | 0.713 | 0.715 | 0.727 | 0.826 | 0.728 | 0.73 | 0.73 | 0.739 | 0.639 | 0.747 | 0.74 | 0.739 | 0.738 |
| pmlb_574_house_16H | unclear | 0 | 0.564 | 0.564 | 0.772 | 56 | 29.6 | 0.609 | 0.814 | 0.606 | 0.776 | 0.77 | 0.772 | 0.424 | 0.804 | 0.799 | 0.813 | 0.806 |
| pmlb_631_fri_c1_500_5 | unclear | 0 | 0.0201 | 0.0201 | 0.725 | 0.0217 | 0.0219 | 0.0216 | 0.0642 | 0.0499 | 0.724 | 0.729 | 0.728 | 0.1 | 0.731 | 0.731 | 0.726 | 0.726 |
| wheat_quality | unclear | 0 | 0.857 | 0.857 | 0.793 | 0.849 | 1.1 | 0.871 | 0.895 | 0.893 | 0.808 | 0.8 | 0.818 | 0.824 | 0.841 | 0.824 | 0.836 | 0.819 |

## ames_housing: one row

Fold 3 holds a house of 4,692 square feet (training maximum 2,898) sold for 160,000. Error of the fold with / without that row: ours 2.01 / .08, dense 0.43 / .10, dense on log y 4.77 / .07, PySR .78 / .20. In the other folds ours is .08 to .40. The set's .469 is this row; the sets with boosting far ahead (.107) do not extrapolate at all.

## The dense state with both noise models (`dense_noise.py`)

The equation is fitted with normal and lognormal noise, the dense state so far with normal only. With both (second variant, found on ames_housing):

| sets | equation | more | more2 | dense | dense2 |
|---|---|---|---|---|---|
| all (47) | 0.416 | 0.397 | 0.396 | 0.486 | 0.518 |
| measured (37) | 0.472 | 0.447 | 0.446 | 0.486 | 0.526 |
| measured, wide (9) | 0.496 | 0.396 | 0.353 | 0.372 | 0.363 |
| measured, not wide (28) | 0.464 | 0.463 | 0.476 | 0.523 | 0.579 |
| simulated (10) | 0.211 | 0.213 | 0.213 | 0.486 | 0.486 |

| sets | gain | median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|
| all (47) | more2 over equation | +0.019 | -0.009 to +0.050 | +0.002 to +0.038 | 0.76 | ahead, amount open |
| all (47) | more2 over more | +0.001 | -0.024 to +0.025 | -0.013 to +0.014 | 0.16 | open |
| measured (37) | more2 over equation | +0.026 | -0.011 to +0.064 | +0.004 to +0.049 | 0.82 | ahead, amount open |
| measured (37) | more2 over more | +0.001 | -0.030 to +0.031 | -0.016 to +0.018 | 0.21 | open |
| measured, wide (9) | more2 over equation | +0.143 | +0.064 to +0.225 | +0.090 to +0.196 | 1.00 | ahead by the amount |
| measured, wide (9) | more2 over more | +0.033 | +0.002 to +0.142 | +0.006 to +0.097 | 0.83 | ahead, amount open |
| measured, not wide (28) | more2 over equation | -0.009 | -0.048 to +0.011 | -0.031 to +0.003 | 0.03 | open |
| measured, not wide (28) | more2 over more | -0.009 | -0.048 to +0.001 | -0.031 to -0.001 | 0.00 | BEHIND |
| simulated (10) | more2 over equation | -0.002 | -0.008 to -0.000 | -0.005 to -0.000 | 0.00 | BEHIND |
| simulated (10) | more2 over more | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 | 0.00 | equal |

sets that change:
uci_auto_mpg {'equation': 0.14, 'more': 0.14, 'more2': 0.144, 'dense': 0.183, 'dense2': 0.147} folds won by equation / dense / dense log: [4, 0, 1] lead of dense log over the equation: [-5, 0, -8, -7, 0]
QSAR-TID-8 {'equation': 0.631, 'more': 0.485, 'more2': 0.486, 'dense': 0.485, 'dense2': 0.486} folds won by equation / dense / dense log: [0, 3, 2] lead of dense log over the equation: [162, 178, 156, 182, 165]
QSAR-TID-10811 {'equation': 0.596, 'more': 0.425, 'more2': 0.414, 'dense': 0.425, 'dense2': 0.414} folds won by equation / dense / dense log: [0, 0, 5] lead of dense log over the equation: [148, 167, 156, 149, 140]
wheat_quality {'equation': 0.857, 'more': 0.857, 'more2': 0.85, 'dense': 0.793, 'dense2': 0.85} folds won by equation / dense / dense log: [0, 0, 5] lead of dense log over the equation: [3, 6, 5, 4, 7]
ames_housing {'equation': 0.469, 'more': 0.469, 'more2': 0.855, 'dense': 0.206, 'dense2': 0.855} folds won by equation / dense / dense log: [0, 0, 5] lead of dense log over the equation: [132, 89, 121, 157, 225]
HousePrices {'equation': 0.355, 'more': 0.358, 'more2': 0.334, 'dense': 0.349, 'dense2': 0.334} folds won by equation / dense / dense log: [0, 0, 5] lead of dense log over the equation: [34, 40, 36, 36, 36]
nutrimouse {'equation': 1.0, 'more': 1.0, 'more2': 0.619, 'dense': 0.691, 'dense2': 0.619} folds won by equation / dense / dense log: [0, 0, 5] lead of dense log over the equation: [4, 4, 6, 5, 4]

It wins the evidence on HousePrices, nutrimouse, QSAR-10811, wheat_quality and ames_housing in all folds, by 3 to 225 nats. In error it gains on nutrimouse (1.00 -> .62) and loses on ames_housing (.47 -> .86, the row above): no gain in total, +.001 (-.030..+.031) on measured sets.

## TabPFN on the 28 older sets (version 10.5.0, weights v2, defaults, CPU; all 140 fits finished; a reference, it gives no equation)

| sets | equation | more evidence | boosting | TabPFN | equation - TabPFN, gain (95%) |
|---|---|---|---|---|---|
| all 28 | .348 | .346 | .334 | .291 | -.056 (-.084 to -.033) |
| measured 18 (none wide) | .424 | .420 | .381 | .350 | -.073 (-.102 to -.046) |
| simulated 10 | .211 | .213 | .249 | .185 | -.021 (-.082 to -.001) |

We are behind it by more than the amount on measured sets. It has the lower error on 14 of the 18, forest_fires is a tie (both 1.00); ours is lower on SWD, ERA and cpu_activity, by .002 to .02. Almost all of the simulated gap is kin8nm (.24); on 5 of those 10 ours is slightly lower. Largest losses on measured sets: house_16H .20, physiochemical_protein .17, ESL .15 (our infinite prediction), no2 .13, california_housing .13, abalone .12, airfoil .11.

## 49 sets (bristle3 and tpod added, both wide; 39 measured) and TabPFN on 41 of them

**Do not quote alone: the lead over Operon and PySR in this section did not repeat on 64 new sets (notes/real_more_results.md).**

Mean error, measured: equation .477, more evidence .455 (37 sets before: .472, .447). Gains, 95% interval:

| measured sets | over | equation | more evidence |
|---|---|---|---|
| all 39 | ridge | +.015 (-.033 to +.065) | +.037 (-.002 to +.081) |
| all 39 | lasso | +.016 (-.029 to +.065) | +.037 (+.002 to +.081) |
| all 39 | boosting | -.017 (-.067 to +.051) | +.005 (-.042 to +.069) |
| all 39 | Operon | +.021 (+.002 to +.049) | +.042 (+.013 to +.091) |
| all 39 | PySR | +.037 (+.009 to +.071) | +.058 (+.024 to +.105) |
| wide 11 | ridge | -.099 (-.175 to -.025) | -.018 (-.094 to +.013) |
| wide 11 | lasso | -.091 (-.153 to -.030) | -.013 (-.052 to +.009) |
| 31 with TabPFN | TabPFN | -.072 (-.113 to -.038) | -.073 (-.114 to -.038) |

On the two added sets the dense state does not help: bristle3 .257 -> .312, tpod .879 -> .889. The evidence chose it in one fold of each.
TabPFN is missing on 8 wide sets, so nothing is said about it on wide data (3 sets only). Of the 13 newer sets it is behind the equation on mu284 (.24 against .03) and by .003 on tpod, ahead on 11; the largest gaps are visualizing_soil (.52 against .14) and ames_housing (.47 against .11, our one oversized house).
Table on the TabPFN sets: `NEED=tabpfn python real_table.py`.

## TabPFN on all 49 sets (all 245 fits finished; replaces the 41-set comparison above)

Mean error .342, equation .423, more evidence .405. Our gain over TabPFN, 95%:

| sets | equation | more evidence |
|---|---|---|
| measured 39 | -.094 (-.137 to -.059) | -.071 (-.116 to -.038) |
| measured, wide 11 | -.130 (-.234 to -.062) | -.049 (-.171 to -.001) |
| measured, not wide 28 | -.079 (-.123 to -.041) | -.077 (-.123 to -.039) |
| simulated 10 | -.021 (-.082 to -.001) | -.023 (-.084 to -.002) |

Wide sets: most of the gap that is left with more evidence is nutrimouse (1.03, capped at 1, against .485); mean difference .059 with it, .014 without. More evidence is ahead on Acute_Myeloid_Leukemia (.27 against .32) and pollution (.38 against .45), behind on the other nine. TabPFN sees at most 500 inputs per ensemble member (package default); five of the wide sets have more than 500 inputs (Acute_Myeloid_Leukemia, both QSAR, cellulose, riboflavin), beyond its documented limit.
