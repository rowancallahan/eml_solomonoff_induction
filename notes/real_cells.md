# Linear packages and boosting on 28 older and 8 wide real sets, by cell

`real_table.py`; five folds, common scale. "gain of ours" is against a331ec8's equation. Leukemia lasso: folds that failed count as the mean (rerun under way). One host for all these fits.

### 36 sets

| method | error | sets worse than the mean | gain of ours over it: median | 95% interval | 80% interval | P(more than the amount) | verdict |
|---|---|---|---|---|---|---|---|
| gbm | 0.354 | 2 | -0.028 | -0.057 to -0.002 | -0.047 to -0.011 | 0.00 | BEHIND |
| dense_or | 0.357 | 2 | -0.025 | -0.053 to -0.006 | -0.042 to -0.012 | 0.00 | BEHIND |
| ridge | 0.462 | 1 | +0.078 | +0.013 to +0.151 | +0.035 to +0.124 | 0.98 | ahead by the amount |
| dense | 0.469 | 1 | +0.085 | +0.020 to +0.158 | +0.042 to +0.131 | 0.99 | ahead by the amount |
| linear | 0.475 | 0 | +0.091 | +0.034 to +0.159 | +0.053 to +0.134 | 1.00 | ahead by the amount |
| lasso | 0.487 | 1 | +0.103 | +0.039 to +0.175 | +0.061 to +0.149 | 1.00 | ahead by the amount |
| boom | 0.552 | 1 | +0.165 | +0.100 to +0.256 | +0.120 to +0.221 | 1.00 | ahead by the amount |
| susier | 0.567 | 1 | +0.181 | +0.113 to +0.272 | +0.135 to +0.237 | 1.00 | ahead by the amount |

### Mean error by cell (sets)

| method | wide, dense (5) | wide, unclear (3) | not wide, sparse (7) | not wide, dense (14) | not wide, unclear (5) | not wide, nls (2) |
|---|---|---|---|---|---|---|
| gbm | 0.394 | 0.482 | 0.224 | 0.250 | 0.456 | 1.000 |
| dense_or | 0.373 | 0.430 | 0.209 | 0.265 | 0.515 | 0.973 |
| ridge | 0.363 | 0.335 | 0.432 | 0.384 | 0.687 | 0.989 |
| dense | 0.373 | 0.341 | 0.432 | 0.398 | 0.686 | 0.990 |
| linear | 0.401 | 0.431 | 0.426 | 0.384 | 0.689 | 0.998 |
| lasso | 0.483 | 0.396 | 0.428 | 0.394 | 0.687 | 0.989 |
| boom | 0.583 | 0.985 | 0.429 | 0.392 | 0.700 | 0.999 |
| susier | 0.647 | 0.752 | 0.427 | 0.460 | 0.699 | 0.994 |

### Every set (error; dense wins n of 5 folds)

| set | cell | dense wins | dense_or | dense | lasso | ridge | linear | gbm | boom | susier |
|---|---|---|---|---|---|---|---|---|---|---|
| Acute_Myeloid_Leukemia | wide, dense | 5 | 0.266 | 0.266 | 0.873 | 0.261 | 0.266 | 0.375 | 0.483 | 0.488 |
| QSAR-TID-10811 | wide, dense | 5 | 0.425 | 0.425 | 0.424 | 0.409 | 0.425 | 0.349 | 0.61 | 0.644 |
| QSAR-TID-8 | wide, dense | 5 | 0.485 | 0.485 | 0.48 | 0.45 | 0.485 | 0.413 | 0.654 | 0.695 |
| pollution | wide, dense | 5 | 0.379 | 0.379 | 0.392 | 0.386 | 0.49 | 0.488 | 0.59 | 0.511 |
| riboflavin | wide, dense | 5 | 0.309 | 0.309 | 0.246 | 0.31 | 0.34 | 0.343 | 0.575 | 0.898 |
| cellulose | wide, unclear | 4 | 0.278 | 0.286 | 0.295 | 0.271 | 0.255 | 0.377 | 1 | 1 |
| nutrimouse | wide, unclear | 0 | 1.03 | 0.691 | 0.841 | 0.686 | 0.992 | 1 | 0.954 | 1 |
| tecator | wide, unclear | 0 | 0.0126 | 0.0461 | 0.0505 | 0.0469 | 0.0461 | 0.0681 | 4.95 | 0.257 |
| ctr23_QSAR_fish_toxicity | dense | 2 | 0.427 | 0.432 | 0.432 | 0.432 | 0.432 | 0.38 | 0.431 | 0.432 |
| ctr23_airfoil_self_noise | dense | 0 | 0.129 | 0.487 | 0.487 | 0.487 | 0.487 | 0.0693 | 0.487 | 0.487 |
| ctr23_california_housing | dense | 0 | 0.312 | 0.32 | 0.321 | 0.32 | 0.32 | 0.236 | 0.325 | 0.378 |
| ctr23_concrete_compressive_strength | dense | 0 | 0.139 | 0.392 | 0.393 | 0.391 | 0.394 | 0.0741 | 0.394 | 0.393 |
| ctr23_grid_stability | dense | 0 | 0.0656 | 0.19 | 0.19 | 0.19 | 0.189 | 0.0881 | 0.189 | 0.189 |
| ctr23_kin8nm | dense | 0 | 0.369 | 0.596 | 0.596 | 0.596 | 0.596 | 0.346 | 0.605 | 0.599 |
| ctr23_naval_propulsion_plant | dense | 0 | 0.00144 | 0.294 | 0.247 | 0.102 | 0.101 | 0.0225 | 0.169 | 1 |
| ctr23_space_ga | dense | 0 | 0.302 | 0.431 | 0.43 | 0.431 | 0.436 | 0.344 | 0.437 | 0.507 |
| pmlb_1027_ESL | dense | 5 | 0.14 | 0.14 | 0.14 | 0.14 | 0.14 | 0.154 | 0.14 | 0.145 |
| pmlb_1028_SWD | dense | 5 | 0.608 | 0.608 | 0.608 | 0.607 | 0.608 | 0.599 | 0.62 | 0.625 |
| pmlb_1030_ERA | dense | 5 | 0.626 | 0.626 | 0.626 | 0.626 | 0.626 | 0.646 | 0.628 | 0.626 |
| pmlb_215_2dplanes | dense | 0 | 0.055 | 0.279 | 0.279 | 0.279 | 0.279 | 0.066 | 0.279 | 0.279 |
| pmlb_547_no2 | dense | 5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.391 | 0.515 | 0.513 |
| pmlb_609_fri_c0_1000_5 | dense | 0 | 0.0403 | 0.273 | 0.272 | 0.273 | 0.272 | 0.0822 | 0.272 | 0.272 |
| ctr23_forest_fires | nls | 0 | 4.32 | 1.02 | 1 | 1.01 | 1 | 1.1 | 1 | 1 |
| pmlb_1201_BNG_breastTumor | nls | 1 | 0.947 | 0.979 | 0.978 | 0.978 | 0.996 | 1.04 | 0.998 | 0.988 |
| ctr23_cpu_activity | sparse | 0 | 0.0213 | 0.303 | 0.301 | 0.303 | 0.301 | 0.0197 | 0.302 | 0.304 |
| ctr23_energy_efficiency | sparse | 0 | 0.00223 | 0.0317 | 0.0318 | 0.0317 | 0.0317 | 0.00846 | 0.0328 | 0.0323 |
| ctr23_pumadyn32nh | sparse | 0 | 0.315 | 0.827 | 0.81 | 0.827 | 0.808 | 0.395 | 0.808 | 0.809 |
| ctr23_red_wine | sparse | 4 | 0.65 | 0.652 | 0.653 | 0.653 | 0.652 | 0.572 | 0.666 | 0.653 |
| pmlb_225_puma8NH | sparse | 0 | 0.316 | 0.662 | 0.659 | 0.662 | 0.657 | 0.379 | 0.657 | 0.657 |
| uci_auto_mpg | sparse | 0 | 0.14 | 0.183 | 0.184 | 0.183 | 0.183 | 0.127 | 0.184 | 0.184 |
| uci_yacht | sparse | 0 | 0.0156 | 0.366 | 0.355 | 0.365 | 0.352 | 0.0666 | 0.352 | 0.352 |
| ctr23_abalone | unclear | 0 | 0.544 | 0.472 | 0.472 | 0.473 | 0.472 | 0.505 | 0.48 | 0.483 |
| ctr23_physiochemical_protein | unclear | 4 | 0.72 | 0.728 | 0.732 | 0.731 | 0.737 | 0.615 | 0.74 | 0.736 |
| ctr23_white_wine | unclear | 2 | 0.728 | 0.73 | 0.73 | 0.73 | 0.739 | 0.639 | 0.747 | 0.739 |
| pmlb_574_house_16H | unclear | 0 | 0.564 | 0.772 | 0.776 | 0.77 | 0.772 | 0.424 | 0.804 | 0.813 |
| pmlb_631_fri_c1_500_5 | unclear | 0 | 0.0201 | 0.725 | 0.724 | 0.729 | 0.728 | 0.1 | 0.731 | 0.726 |
