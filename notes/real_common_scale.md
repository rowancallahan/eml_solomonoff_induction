# Real development sets on the common scale (training mean, all held-out rows)

not complete, left out: []

### 28 sets

| method | error | sets worse than the mean | gain of ours over it: median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|
| dense_or | 0.346 | 1 | -0.000 | -0.017 to +0.007 | -0.009 to +0.004 | 0.00 | equal |
| ours | 0.348 | 1 |  | | | |  |
| operon_mdl | 0.355 | 1 | +0.007 | -0.006 to +0.019 | -0.001 to +0.015 | 0.31 | open |
| operon_length | 0.369 | 2 | +0.017 | -0.001 to +0.061 | +0.005 to +0.042 | 0.74 | ahead, amount open |
| pysr_pick | 0.378 | 1 | +0.028 | +0.002 to +0.074 | +0.011 to +0.053 | 0.91 | ahead by the amount |
| operon_bic | 0.394 | 3 | +0.043 | +0.008 to +0.103 | +0.018 to +0.079 | 0.96 | ahead by the amount |
| pysr | 0.448 | 1 | +0.098 | +0.061 to +0.150 | +0.074 to +0.129 | 1.00 | ahead by the amount |
| dense | 0.500 | 1 | +0.150 | +0.089 to +0.226 | +0.109 to +0.197 | 1.00 | ahead by the amount |

### Mean error by cell (sets)

| method | not wide, sparse (7) | not wide, dense (14) | not wide, unclear (5) | not wide, nls (2) |
|---|---|---|---|---|
| dense_or | 0.209 | 0.265 | 0.515 | 0.973 |
| ours | 0.206 | 0.275 | 0.504 | 0.962 |
| operon_mdl | 0.208 | 0.287 | 0.504 | 0.969 |
| operon_length | 0.218 | 0.284 | 0.576 | 0.969 |
| pysr_pick | 0.213 | 0.327 | 0.512 | 0.977 |
| operon_bic | 0.248 | 0.282 | 0.680 | 0.970 |
| pysr | 0.246 | 0.410 | 0.628 | 0.974 |
| dense | 0.432 | 0.398 | 0.686 | 0.990 |

### Every set (error; dense wins n of 5 folds)

| set | cell | dense wins | ours | dense_or | dense | operon_length | operon_bic | operon_mdl | pysr | pysr_pick |
|---|---|---|---|---|---|---|---|---|---|---|
| ctr23_QSAR_fish_toxicity | dense | 2 | 0.409 | 0.427 | 0.432 | 0.425 | 0.536 | 0.418 | 0.515 | 0.419 |
| ctr23_airfoil_self_noise | dense | 0 | 0.129 | 0.129 | 0.487 | 0.184 | 0.182 | 0.186 | 0.352 | 0.248 |
| ctr23_california_housing | dense | 0 | 0.312 | 0.312 | 0.32 | 0.312 | 0.311 | 0.283 | 0.39 | 0.318 |
| ctr23_concrete_compressive_strength | dense | 0 | 0.139 | 0.139 | 0.392 | 0.162 | 0.161 | 0.165 | 0.244 | 0.191 |
| ctr23_grid_stability | dense | 0 | 0.0656 | 0.0656 | 0.19 | 0.11 | 0.108 | 0.113 | 0.22 | 0.158 |
| ctr23_kin8nm | dense | 0 | 0.369 | 0.369 | 0.596 | 0.334 | 0.332 | 0.332 | 0.449 | 0.356 |
| ctr23_naval_propulsion_plant | dense | 0 | 0.00144 | 0.00144 | 0.294 | 0.00275 | 0.00275 | 0.00274 | 0.539 | 0.464 |
| ctr23_space_ga | dense | 0 | 0.302 | 0.302 | 0.431 | 0.349 | 0.348 | 0.377 | 0.58 | 0.401 |
| pmlb_1027_ESL | dense | 5 | 0.296 | 0.14 | 0.14 | 0.289 | 0.152 | 0.294 | 0.158 | 0.143 |
| pmlb_1028_SWD | dense | 5 | 0.61 | 0.608 | 0.608 | 0.605 | 0.597 | 0.647 | 0.746 | 0.624 |
| pmlb_1030_ERA | dense | 5 | 0.626 | 0.626 | 0.626 | 0.614 | 0.615 | 0.628 | 0.769 | 0.64 |
| pmlb_215_2dplanes | dense | 0 | 0.055 | 0.055 | 0.279 | 0.0546 | 0.0545 | 0.0546 | 0.0999 | 0.0705 |
| pmlb_547_no2 | dense | 5 | 0.5 | 0.5 | 0.5 | 0.496 | 0.508 | 0.482 | 0.614 | 0.503 |
| pmlb_609_fri_c0_1000_5 | dense | 0 | 0.0403 | 0.0403 | 0.273 | 0.0397 | 0.0393 | 0.0401 | 0.0589 | 0.0475 |
| ctr23_forest_fires | nls | 0 | 4.32 | 4.32 | 1.02 | 7.41e+03 | 7.41e+03 | 7.41e+03 | 1.18 | 1.03 |
| pmlb_1201_BNG_breastTumor | nls | 1 | 0.923 | 0.947 | 0.979 | 0.938 | 0.941 | 0.939 | 0.947 | 0.955 |
| ctr23_cpu_activity | sparse | 0 | 0.0213 | 0.0213 | 0.303 | 0.0204 | 0.0204 | 0.0219 | 0.04 | 0.0297 |
| ctr23_energy_efficiency | sparse | 0 | 0.00223 | 0.00223 | 0.0317 | 0.00287 | 0.00287 | 0.00296 | 0.0332 | 0.0233 |
| ctr23_pumadyn32nh | sparse | 0 | 0.315 | 0.315 | 0.827 | 0.315 | 0.317 | 0.315 | 0.315 | 0.315 |
| ctr23_red_wine | sparse | 4 | 0.635 | 0.65 | 0.652 | 0.635 | 0.621 | 0.638 | 0.757 | 0.65 |
| pmlb_225_puma8NH | sparse | 0 | 0.316 | 0.316 | 0.662 | 0.319 | 0.315 | 0.318 | 0.419 | 0.314 |
| uci_auto_mpg | sparse | 0 | 0.14 | 0.14 | 0.183 | 0.229 | 0.458 | 0.158 | 0.153 | 0.152 |
| uci_yacht | sparse | 0 | 0.0156 | 0.0156 | 0.366 | 0.00266 | 0.00267 | 0.00233 | 0.005 | 0.00444 |
| ctr23_abalone | unclear | 0 | 0.544 | 0.544 | 0.472 | 0.439 | 5.2 | 0.44 | 0.569 | 0.451 |
| ctr23_physiochemical_protein | unclear | 4 | 0.674 | 0.72 | 0.728 | 0.705 | 0.665 | 0.723 | 0.865 | 0.726 |
| ctr23_white_wine | unclear | 2 | 0.715 | 0.728 | 0.73 | 0.713 | 0.715 | 0.727 | 0.826 | 0.728 |
| pmlb_574_house_16H | unclear | 0 | 0.564 | 0.564 | 0.772 | 56 | 29.6 | 0.609 | 0.814 | 0.606 |
| pmlb_631_fri_c1_500_5 | unclear | 0 | 0.0201 | 0.0201 | 0.725 | 0.0217 | 0.0219 | 0.0216 | 0.0642 | 0.0499 |

## 8 wide sets
not complete, left out: []

### 8 sets

| method | error | sets worse than the mean | gain of ours over it: median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|
| ridge | 0.352 | 0 | -0.157 | -0.224 to -0.069 | -0.202 to -0.100 | 0.00 | BEHIND |
| dense | 0.361 | 0 | -0.148 | -0.218 to -0.060 | -0.195 to -0.091 | 0.00 | BEHIND |
| dense_or | 0.394 | 1 | -0.113 | -0.177 to -0.042 | -0.156 to -0.065 | 0.00 | BEHIND |
| linear | 0.412 | 0 | -0.095 | -0.142 to -0.034 | -0.130 to -0.055 | 0.00 | BEHIND |
| gbm | 0.427 | 0 | -0.081 | -0.159 to +0.009 | -0.134 to -0.023 | 0.02 | BEHIND |
| boom_all | 0.440 | 0 | -0.065 | -0.118 to -0.020 | -0.101 to -0.034 | 0.00 | BEHIND |
| lasso | 0.450 | 0 | -0.066 | -0.169 to +0.113 | -0.140 to +0.042 | 0.17 | open |
| susier_all | 0.501 | 0 | -0.002 | -0.082 to +0.058 | -0.053 to +0.038 | 0.37 | open |
| ours | 0.506 | 1 |  | | | |  |
| operon_mdl | 0.563 | 2 | +0.053 | -0.016 to +0.157 | +0.007 to +0.115 | 0.88 | ahead, amount open |
| operon_length | 0.578 | 1 | +0.069 | -0.012 to +0.168 | +0.017 to +0.131 | 0.93 | ahead by the amount |
| operon_bic | 0.583 | 2 | +0.073 | -0.000 to +0.174 | +0.024 to +0.136 | 0.95 | ahead by the amount |
| pysr_pick | 0.609 | 1 | +0.099 | +0.044 to +0.188 | +0.061 to +0.153 | 1.00 | ahead by the amount |
| susier | 0.687 | 0 | +0.170 | +0.035 to +0.386 | +0.075 to +0.302 | 0.99 | ahead by the amount |
| pysr | 0.722 | 2 | +0.205 | +0.089 to +0.401 | +0.124 to +0.322 | 1.00 | ahead by the amount |
| boom | 0.733 | 1 | +0.208 | +0.038 to +0.520 | +0.078 to +0.405 | 1.00 | ahead by the amount |

### Mean error by cell (sets)

| method | wide, dense (5) | wide, unclear (3) |
|---|---|---|
| ridge | 0.363 | 0.335 |
| dense | 0.373 | 0.341 |
| dense_or | 0.373 | 0.430 |
| linear | 0.401 | 0.431 |
| gbm | 0.394 | 0.482 |
| boom_all | 0.476 | 0.379 |
| lasso | 0.483 | 0.396 |
| susier_all | 0.547 | 0.426 |
| ours | 0.560 | 0.416 |
| operon_mdl | 0.660 | 0.402 |
| operon_length | 0.637 | 0.479 |
| operon_bic | 0.644 | 0.480 |
| pysr_pick | 0.693 | 0.470 |
| susier | 0.647 | 0.752 |
| pysr | 0.746 | 0.681 |
| boom | 0.583 | 0.985 |

### Every set (error; dense wins n of 5 folds)
