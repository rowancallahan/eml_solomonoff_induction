# All kinds of methods on 28 older and 8 wide real sets, by cell

`real_table.py all`; five folds, common scale. ours: the equation of a331ec8; dense_or: more evidence. Fits of ours, Operon and PySR on several hosts at 120 reference seconds; linear packages and boosting on one host. Leukemia lasso: folds 1-4 rerun with a longer limit (1,040-1,320 s each; they had been cut at 571 s). operon_mdl and pysr_pick are the best of their picks on these same sets, which favours them. TabPFN follows.

**Ten of the 28 older sets are not measurements** (kin8nm, puma8NH, pumadyn32nh, 2dplanes, two fri_c sets, grid_stability, naval_propulsion, energy_efficiency, BNG_breastTumor: simulators or generators). Split, mean error and gain with 95% interval:

| sets | equation | more evidence | boosting | Operon | PySR | ridge | lasso |
|---|---|---|---|---|---|---|---|
| measured, 26 | .449 | .412 | .395 | .473 | .489 | .460 | .468 |
| of them not wide, 18 | .424 | .420 | .381 | .433 | .435 | .508 | .508 |
| simulated, 10 | .211 | .213 | .249 | .214 | .275 | .467 | .479 |

On measured, not wide data the equation beats ridge by +.082 (+.025..+.152), not by the +.143 of all 28; it is BEHIND boosting, -.043 (-.068..-.019); Operon +.010 (-.010..+.025) and PySR +.012 (-.018..+.036) are open. On the simulated sets it beats boosting by +.038 (+.018..+.058). Earlier statements that change on the 26 measured sets (18 not wide): the equation against ridge on all sets, +.078 -> +.010, open; against lasso +.087 -> +.018, open; more evidence against boosting, level -> behind at 80%; more evidence against the equation +.035 (+.010..+.072), but only through the wide sets: not wide +.001 (-.008..+.027). No change: joint model against more evidence (+.006, open), Operon open, the two infinite predictions (both on measured sets).

So statements about "real data" must use the measured sets only.

### 36 sets

| method | error | sets worse than the mean | gain of ours over it: median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|
| gbm | 0.354 | 2 | -0.028 | -0.057 to -0.002 | -0.047 to -0.011 | 0.00 | BEHIND |
| dense_or | 0.357 | 2 | -0.025 | -0.053 to -0.006 | -0.042 to -0.012 | 0.00 | BEHIND |
| ours | 0.383 | 2 |  | | | |  |
| operon_mdl | 0.401 | 3 | +0.017 | -0.001 to +0.045 | +0.005 to +0.033 | 0.77 | ahead, amount open |
| operon_length | 0.415 | 3 | +0.030 | +0.005 to +0.070 | +0.013 to +0.054 | 0.94 | ahead by the amount |
| pysr_pick | 0.429 | 2 | +0.045 | +0.018 to +0.086 | +0.027 to +0.069 | 0.99 | ahead by the amount |
| operon_bic | 0.436 | 5 | +0.051 | +0.016 to +0.101 | +0.027 to +0.082 | 0.99 | ahead by the amount |
| ridge | 0.462 | 1 | +0.078 | +0.013 to +0.151 | +0.035 to +0.124 | 0.98 | ahead by the amount |
| dense | 0.469 | 1 | +0.085 | +0.020 to +0.158 | +0.042 to +0.131 | 0.99 | ahead by the amount |
| lasso | 0.471 | 1 | +0.087 | +0.025 to +0.158 | +0.046 to +0.132 | 0.99 | ahead by the amount |
| linear | 0.475 | 0 | +0.091 | +0.034 to +0.159 | +0.053 to +0.134 | 1.00 | ahead by the amount |
| boom_all | 0.484 | 0 | +0.099 | +0.045 to +0.166 | +0.063 to +0.141 | 1.00 | ahead by the amount |
| pysr | 0.509 | 3 | +0.123 | +0.081 to +0.185 | +0.094 to +0.160 | 1.00 | ahead by the amount |
| susier_all | 0.525 | 1 | +0.139 | +0.077 to +0.226 | +0.097 to +0.192 | 1.00 | ahead by the amount |
| boom | 0.552 | 1 | +0.165 | +0.100 to +0.256 | +0.120 to +0.221 | 1.00 | ahead by the amount |
| susier | 0.567 | 1 | +0.181 | +0.113 to +0.272 | +0.135 to +0.237 | 1.00 | ahead by the amount |

### Mean error by cell (sets)

| method | wide, dense (5) | wide, unclear (3) | not wide, sparse (7) | not wide, dense (14) | not wide, unclear (5) | not wide, nls (2) |
|---|---|---|---|---|---|---|
| gbm | 0.394 | 0.482 | 0.224 | 0.250 | 0.456 | 1.000 |
| dense_or | 0.373 | 0.430 | 0.209 | 0.265 | 0.515 | 0.973 |
| ours | 0.560 | 0.416 | 0.206 | 0.275 | 0.504 | 0.962 |
| operon_mdl | 0.660 | 0.402 | 0.208 | 0.287 | 0.504 | 0.969 |
| operon_length | 0.637 | 0.479 | 0.218 | 0.284 | 0.576 | 0.969 |
| pysr_pick | 0.693 | 0.470 | 0.213 | 0.327 | 0.512 | 0.977 |
| operon_bic | 0.644 | 0.480 | 0.248 | 0.282 | 0.680 | 0.970 |
| ridge | 0.363 | 0.335 | 0.432 | 0.384 | 0.687 | 0.989 |
| dense | 0.373 | 0.341 | 0.432 | 0.398 | 0.686 | 0.990 |
| lasso | 0.369 | 0.396 | 0.428 | 0.394 | 0.687 | 0.989 |
| linear | 0.401 | 0.431 | 0.426 | 0.384 | 0.689 | 0.998 |
| boom_all | 0.476 | 0.379 | 0.428 | 0.387 | 0.697 | 0.997 |
| pysr | 0.746 | 0.681 | 0.246 | 0.410 | 0.628 | 0.974 |
| susier_all | 0.547 | 0.426 | 0.427 | 0.460 | 0.697 | 0.994 |
| boom | 0.583 | 0.985 | 0.429 | 0.392 | 0.700 | 0.999 |
| susier | 0.647 | 0.752 | 0.427 | 0.460 | 0.699 | 0.994 |

### Gain of the equation (ours) and of more evidence (dense_or) over the others

| sets | ours | other | median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|
| all (36) | ours | ridge | +0.078 | +0.013 to +0.151 | +0.035 to +0.124 | 0.98 | ahead by the amount |
| all (36) | ours | lasso | +0.087 | +0.025 to +0.158 | +0.046 to +0.132 | 0.99 | ahead by the amount |
| all (36) | ours | gbm | -0.028 | -0.057 to -0.002 | -0.047 to -0.011 | 0.00 | BEHIND |
| all (36) | ours | operon_mdl | +0.017 | -0.001 to +0.045 | +0.005 to +0.033 | 0.77 | ahead, amount open |
| all (36) | ours | pysr_pick | +0.045 | +0.018 to +0.086 | +0.027 to +0.069 | 0.99 | ahead by the amount |
| all (36) | dense_or | ridge | +0.103 | +0.050 to +0.169 | +0.067 to +0.144 | 1.00 | ahead by the amount |
| all (36) | dense_or | lasso | +0.112 | +0.063 to +0.176 | +0.079 to +0.152 | 1.00 | ahead by the amount |
| all (36) | dense_or | gbm | -0.002 | -0.024 to +0.018 | -0.016 to +0.011 | 0.12 | open |
| all (36) | dense_or | operon_mdl | +0.041 | +0.012 to +0.093 | +0.021 to +0.071 | 0.98 | ahead by the amount |
| all (36) | dense_or | pysr_pick | +0.070 | +0.036 to +0.122 | +0.046 to +0.102 | 1.00 | ahead by the amount |
| wide (8) | ours | ridge | -0.157 | -0.224 to -0.069 | -0.202 to -0.100 | 0.00 | BEHIND |
| wide (8) | ours | lasso | -0.130 | -0.191 to -0.047 | -0.172 to -0.077 | 0.00 | BEHIND |
| wide (8) | ours | gbm | -0.081 | -0.159 to +0.009 | -0.134 to -0.023 | 0.02 | BEHIND |
| wide (8) | ours | operon_mdl | +0.053 | -0.016 to +0.157 | +0.007 to +0.115 | 0.88 | ahead, amount open |
| wide (8) | ours | pysr_pick | +0.099 | +0.044 to +0.188 | +0.061 to +0.153 | 1.00 | ahead by the amount |
| wide (8) | dense_or | ridge | -0.033 | -0.131 to +0.001 | -0.091 to -0.007 | 0.00 | BEHIND |
| wide (8) | dense_or | lasso | -0.012 | -0.065 to +0.015 | -0.044 to +0.008 | 0.07 | open |
| wide (8) | dense_or | gbm | +0.033 | -0.017 to +0.075 | +0.001 to +0.062 | 0.82 | ahead, amount open |
| wide (8) | dense_or | operon_mdl | +0.163 | +0.049 to +0.327 | +0.083 to +0.263 | 1.00 | ahead by the amount |
| wide (8) | dense_or | pysr_pick | +0.213 | +0.114 to +0.329 | +0.147 to +0.285 | 1.00 | ahead by the amount |
| not wide (28) | ours | ridge | +0.143 | +0.084 to +0.219 | +0.103 to +0.190 | 1.00 | ahead by the amount |
| not wide (28) | ours | lasso | +0.148 | +0.088 to +0.222 | +0.107 to +0.194 | 1.00 | ahead by the amount |
| not wide (28) | ours | gbm | -0.014 | -0.037 to +0.008 | -0.029 to +0.000 | 0.02 | open |
| not wide (28) | ours | operon_mdl | +0.007 | -0.006 to +0.019 | -0.001 to +0.015 | 0.31 | open |
| not wide (28) | ours | pysr_pick | +0.028 | +0.002 to +0.074 | +0.011 to +0.053 | 0.91 | ahead by the amount |
| not wide (28) | dense_or | ridge | +0.144 | +0.088 to +0.220 | +0.106 to +0.191 | 1.00 | ahead by the amount |
| not wide (28) | dense_or | lasso | +0.149 | +0.091 to +0.223 | +0.110 to +0.194 | 1.00 | ahead by the amount |
| not wide (28) | dense_or | gbm | -0.012 | -0.035 to +0.008 | -0.027 to +0.001 | 0.02 | open |
| not wide (28) | dense_or | operon_mdl | +0.008 | -0.006 to +0.025 | -0.001 to +0.018 | 0.40 | open |
| not wide (28) | dense_or | pysr_pick | +0.028 | +0.008 to +0.074 | +0.014 to +0.054 | 0.96 | ahead by the amount |

### Every set (error; dense wins n of 5 folds)

| set | cell | dense wins | ours | dense_or | dense | operon_length | operon_bic | operon_mdl | pysr | pysr_pick | lasso | ridge | linear | gbm | boom | boom_all | susier | susier_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Acute_Myeloid_Leukemia | wide, dense | 5 | 0.431 | 0.266 | 0.266 | 0.541 | 0.534 | 0.553 | 0.732 | 0.593 | 0.303 | 0.261 | 0.266 | 0.375 | 0.483 | 0.427 | 0.488 | 0.478 |
| QSAR-TID-10811 | wide, dense | 5 | 0.596 | 0.425 | 0.425 | 0.626 | 0.629 | 0.676 | 0.837 | 0.678 | 0.424 | 0.409 | 0.425 | 0.349 | 0.61 | 0.574 | 0.644 | 0.639 |
| QSAR-TID-8 | wide, dense | 5 | 0.631 | 0.485 | 0.485 | 0.686 | 0.682 | 0.702 | 0.886 | 0.711 | 0.48 | 0.45 | 0.485 | 0.413 | 0.654 | 0.586 | 0.695 | 0.675 |
| pollution | wide, dense | 5 | 0.653 | 0.379 | 0.379 | 0.987 | 2.13 | 1.04 | 0.637 | 0.646 | 0.392 | 0.386 | 0.49 | 0.488 | 0.59 | 0.476 | 0.511 | 0.466 |
| riboflavin | wide, dense | 5 | 0.488 | 0.309 | 0.309 | 0.346 | 0.377 | 0.37 | 0.637 | 0.838 | 0.246 | 0.31 | 0.34 | 0.343 | 0.575 | 0.319 | 0.898 | 0.474 |
| cellulose | wide, unclear | 4 | 0.236 | 0.278 | 0.286 | 0.435 | 0.438 | 0.204 | 16.6 | 0.375 | 0.295 | 0.271 | 0.255 | 0.377 | 1 | 0.214 | 1 | 0.385 |
| nutrimouse | wide, unclear | 0 | 1.03 | 1.03 | 0.691 | 2.32e+04 | 24.4 | 2e+04 | 3.39 | 3.17 | 0.841 | 0.686 | 0.992 | 1 | 0.954 | 0.868 | 1 | 0.838 |
| tecator | wide, unclear | 0 | 0.0126 | 0.0126 | 0.0461 | 0.00253 | 0.00246 | 0.00307 | 0.0432 | 0.0357 | 0.0505 | 0.0469 | 0.0461 | 0.0681 | 4.95 | 0.0545 | 0.257 | 0.0539 |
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
| pmlb_1201_BNG_breastTumor | nls | 1 | 0.923 | 0.947 | 0.979 | 0.938 | 0.941 | 0.939 | 0.947 | 0.955 | 0.978 | 0.978 | 0.996 | 1.04 | 0.998 | 0.995 | 0.988 | 0.988 |
| ctr23_cpu_activity | sparse | 0 | 0.0213 | 0.0213 | 0.303 | 0.0204 | 0.0204 | 0.0219 | 0.04 | 0.0297 | 0.301 | 0.303 | 0.301 | 0.0197 | 0.302 | 0.302 | 0.304 | 0.303 |
| ctr23_energy_efficiency | sparse | 0 | 0.00223 | 0.00223 | 0.0317 | 0.00287 | 0.00287 | 0.00296 | 0.0332 | 0.0233 | 0.0318 | 0.0317 | 0.0317 | 0.00846 | 0.0328 | 0.0324 | 0.0323 | 0.0321 |
| ctr23_pumadyn32nh | sparse | 0 | 0.315 | 0.315 | 0.827 | 0.315 | 0.317 | 0.315 | 0.315 | 0.315 | 0.81 | 0.827 | 0.808 | 0.395 | 0.808 | 0.808 | 0.809 | 0.809 |
| ctr23_red_wine | sparse | 4 | 0.635 | 0.65 | 0.652 | 0.635 | 0.621 | 0.638 | 0.757 | 0.65 | 0.653 | 0.653 | 0.652 | 0.572 | 0.666 | 0.659 | 0.653 | 0.654 |
| pmlb_225_puma8NH | sparse | 0 | 0.316 | 0.316 | 0.662 | 0.319 | 0.315 | 0.318 | 0.419 | 0.314 | 0.659 | 0.662 | 0.657 | 0.379 | 0.657 | 0.657 | 0.657 | 0.657 |
| uci_auto_mpg | sparse | 0 | 0.14 | 0.14 | 0.183 | 0.229 | 0.458 | 0.158 | 0.153 | 0.152 | 0.184 | 0.183 | 0.183 | 0.127 | 0.184 | 0.184 | 0.184 | 0.184 |
| uci_yacht | sparse | 0 | 0.0156 | 0.0156 | 0.366 | 0.00266 | 0.00267 | 0.00233 | 0.005 | 0.00444 | 0.355 | 0.365 | 0.352 | 0.0666 | 0.352 | 0.352 | 0.352 | 0.352 |
| ctr23_abalone | unclear | 0 | 0.544 | 0.544 | 0.472 | 0.439 | 5.2 | 0.44 | 0.569 | 0.451 | 0.472 | 0.473 | 0.472 | 0.505 | 0.48 | 0.479 | 0.483 | 0.482 |
| ctr23_physiochemical_protein | unclear | 4 | 0.674 | 0.72 | 0.728 | 0.705 | 0.665 | 0.723 | 0.865 | 0.726 | 0.732 | 0.731 | 0.737 | 0.615 | 0.74 | 0.736 | 0.736 | 0.736 |
| ctr23_white_wine | unclear | 2 | 0.715 | 0.728 | 0.73 | 0.713 | 0.715 | 0.727 | 0.826 | 0.728 | 0.73 | 0.73 | 0.739 | 0.639 | 0.747 | 0.74 | 0.739 | 0.738 |
| pmlb_574_house_16H | unclear | 0 | 0.564 | 0.564 | 0.772 | 56 | 29.6 | 0.609 | 0.814 | 0.606 | 0.776 | 0.77 | 0.772 | 0.424 | 0.804 | 0.799 | 0.813 | 0.806 |
| pmlb_631_fri_c1_500_5 | unclear | 0 | 0.0201 | 0.0201 | 0.725 | 0.0217 | 0.0219 | 0.0216 | 0.0642 | 0.0499 | 0.724 | 0.729 | 0.728 | 0.1 | 0.731 | 0.731 | 0.726 | 0.726 |
