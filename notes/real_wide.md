# The 8 wide development sets, five folds

`real_new_report.py`, a331ec8, 120 reference seconds for ours, Operon, PySR; the linear packages ran without that limit up to 571 s raw. lasso ran out of time on 4 of 5 folds of Acute_Myeloid_Leukemia, which count as the mean. susier, boom: posterior-mean coefficients of the inputs with inclusion > .5; _all: of every input. linear: class Linear of infer.py (linear_only). TabPFN follows.

sets 8 | not complete, left out: []

| method | mean of capped errors | median | sets worse than the mean | failed folds | ours - it | p | ours better / worse by > .02 |
|---|---|---|---|---|---|---|---|
| ridge | 0.352 | 0.348 | 0 | 0 | +0.154 | 0.03 | 2 / 6 |
| linear | 0.412 | 0.383 | 0 | 0 | +0.094 | 0.05 | 1 / 5 |
| gbm | 0.427 | 0.376 | 0 | 0 | +0.079 | 0.12 | 2 / 5 |
| boom_all | 0.440 | 0.452 | 0 | 0 | +0.066 | 0.05 | 1 / 6 |
| lasso | 0.450 | 0.408 | 0 | 4 | +0.056 | 0.52 | 3 / 5 |
| susier_all | 0.501 | 0.476 | 0 | 0 | +0.005 | 0.94 | 5 / 2 |
| ours | 0.506 | 0.542 | 1 | 0 | +0.000 | 1.00 | 0 / 0 |
| operon_mdl | 0.563 | 0.614 | 2 | 0 | -0.057 | 0.31 | 4 / 2 |
| operon_length | 0.578 | 0.584 | 1 | 0 | -0.072 | 0.22 | 5 / 1 |
| operon_bic | 0.583 | 0.581 | 2 | 0 | -0.077 | 0.19 | 5 / 1 |
| pysr_pick | 0.609 | 0.662 | 1 | 0 | -0.103 | 0.03 | 6 / 0 |
| susier | 0.687 | 0.669 | 0 | 0 | -0.181 | 0.12 | 6 / 1 |
| pysr | 0.722 | 0.785 | 2 | 0 | -0.216 | 0.03 | 6 / 0 |
| boom | 0.733 | 0.632 | 1 | 0 | -0.227 | 0.16 | 5 / 2 |

Error per set (terms or nodes kept, mean over folds)

| set | ridge | linear | gbm | boom_all | lasso | susier_all | ours | operon_mdl | operon_length | operon_bic | pysr_pick | susier | pysr | boom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QSAR-TID-10811 | 0.409 | 0.425 (1024) | 0.349 | 0.574 (215) | 0.424 (289) | 0.639 (1024) | 0.596 (24) | 0.676 (20) | 0.626 (30) | 0.629 (31) | 0.678 (22) | 0.644 (10) | 0.837 (5) | 0.610 (13) |
| QSAR-TID-8 | 0.450 | 0.485 (1023) | 0.413 | 0.586 (216) | 0.480 (259) | 0.675 (1023) | 0.631 (36) | 0.702 (21) | 0.686 (29) | 0.682 (32) | 0.711 (23) | 0.695 (10) | 0.886 (3) | 0.654 (14) |
| Acute_Myeloid_Leukemia | 0.261 | 0.266 (4251) | 0.375 | 0.427 (356) | 0.873 (435) | 0.478 (4251) | 0.431 (39) | 0.553 (22) | 0.541 (27) | 0.534 (31) | 0.593 (16) | 0.488 (10) | 0.732 (5) | 0.483 (18) |
| nutrimouse | 0.686 | 0.992 (0) | 1.000 | 0.868 (116) | 0.841 (12) | 0.838 (120) | 1.029 (0) | 20014.549 (23) | 23227.961 (30) | 24.418 (33) | 3.174 (25) | 1.000 (0) | 3.390 (29) | 0.954 (0) |
| riboflavin | 0.310 | 0.340 (4) | 0.343 | 0.319 (637) | 0.246 (42) | 0.474 (4088) | 0.488 (6) | 0.370 (17) | 0.346 (26) | 0.377 (32) | 0.838 (10) | 0.898 (1) | 0.637 (22) | 0.575 (2) |
| pollution | 0.386 | 0.490 (3) | 0.488 | 0.476 (15) | 0.392 (9) | 0.466 (15) | 0.653 (5) | 1.038 (17) | 0.987 (22) | 2.135 (33) | 0.646 (8) | 0.511 (5) | 0.637 (22) | 0.590 (2) |
| cellulose | 0.271 | 0.255 (5) | 0.377 | 0.214 (1118) | 0.295 (98) | 0.385 (1201) | 0.236 (9) | 0.204 (13) | 0.435 (20) | 0.438 (31) | 0.375 (12) | 1.000 (0) | 16.644 (13) | 1.000 (0) |
| tecator | 0.047 | 0.046 (10) | 0.068 | 0.055 (121) | 0.051 (44) | 0.054 (122) | 0.013 (19) | 0.003 (22) | 0.003 (29) | 0.002 (30) | 0.036 (29) | 0.257 (6) | 0.043 (22) | 4.949 (3) |

Peak memory of our fits, GB: {'QSAR-TID-10811': 0.6, 'QSAR-TID-8': 0.53, 'Acute_Myeloid_Leukemia': 1.74, 'nutrimouse': 0.13, 'riboflavin': 0.39, 'pollution': 0.14, 'cellulose': 0.43, 'tecator': 0.22}
Not ok: [('Acute_Myeloid_Leukemia', 'f1', 'lasso', 'exit 124', 'r increasing regularisation. Duality gap: 1.581242e-01, tolerance: 8.887e-02\n  model = cd_fast.enet_coordinate_descent(\n'), ('Acute_Myeloid_Leukemia', 'f2', 'lasso', 'exit 124', 'r increasing regularisation. Duality gap: 1.560154e-01, tolerance: 9.261e-02\n  model = cd_fast.enet_coordinate_descent(\n'), ('Acute_Myeloid_Leukemia', 'f3', 'lasso', 'exit 124', 'r increasing regularisation. Duality gap: 2.222184e-01, tolerance: 9.727e-02\n  model = cd_fast.enet_coordinate_descent(\n'), ('Acute_Myeloid_Leukemia', 'f4', 'lasso', 'exit 124', 'r increasing regularisation. Duality gap: 2.156105e-01, tolerance: 9.226e-02\n  model = cd_fast.enet_coordinate_descent(\n')]

## The dense linear state as one more hypothesis (`dense_check.py`, offline, first and only variant)

| set | dense - ours, log evidence (nats), mean | folds dense wins | error ours | error dense | error of the higher lp |
|---|---|---|---|---|---|
| QSAR-TID-8 | +172.2 | 5 / 5 | 0.630 | 0.484 | 0.484 |
| QSAR-TID-10811 | +82.6 | 5 / 5 | 0.601 | 0.430 | 0.430 |
| pollution | +9.0 | 5 / 5 | 0.656 | 0.357 | 0.357 |
| riboflavin | +11.7 | 5 / 5 | 0.505 | 0.309 | 0.309 |
| cellulose | +5.2 | 4 / 5 | 0.244 | 0.296 | 0.284 |
| Acute_Myeloid_Leukemia | +248.7 | 5 / 5 | 0.434 | 0.268 | 0.268 |
| nutrimouse | -20.5 | 0 / 5 | 0.756 | 0.636 | 0.756 |
| tecator | -88.1 | 0 / 5 | 0.015 | 0.045 | 0.015 |
| mean | | | 0.480 | 0.353 | 0.363 |

The 28 older sets (error against the training median):

| set | dense - ours, log evidence (nats), mean | folds dense wins | error ours | error dense | error of the higher lp |
|---|---|---|---|---|---|
| ctr23_kin8nm | -179.3 | 0 / 5 | 0.376 | 0.599 | 0.376 |
| ctr23_grid_stability | -488.3 | 0 / 5 | 0.066 | 0.190 | 0.066 |
| pmlb_1030_ERA | +10.2 | 5 / 5 | 0.622 | 0.622 | 0.622 |
| ctr23_cpu_activity | -1478.4 | 0 / 5 | 0.021 | 0.281 | 0.021 |
| pmlb_1027_ESL | +11.5 | 5 / 5 | 0.310 | 0.138 | 0.138 |
| pmlb_609_fri_c0_1000_5 | -698.3 | 0 / 5 | 0.041 | 0.274 | 0.041 |
| ctr23_space_ga | -175.7 | 0 / 5 | 0.304 | 0.432 | 0.304 |
| ctr23_naval_propulsion_plant | -3378.1 | 0 / 5 | 0.001 | 0.294 | 0.001 |
| uci_yacht | -636.5 | 0 / 5 | 0.014 | 0.329 | 0.014 |
| uci_auto_mpg | -72.7 | 0 / 5 | 0.139 | 0.179 | 0.139 |
| ctr23_physiochemical_protein | +3.6 | 4 / 5 | 0.556 | 0.600 | 0.594 |
| pmlb_631_fri_c1_500_5 | -627.3 | 0 / 5 | 0.020 | 0.721 | 0.020 |
| ctr23_abalone | -203.2 | 0 / 5 | 0.537 | 0.455 | 0.537 |
| ctr23_airfoil_self_noise | -626.5 | 0 / 5 | 0.128 | 0.481 | 0.128 |
| ctr23_california_housing | -246.5 | 0 / 5 | 0.300 | 0.307 | 0.300 |
| pmlb_547_no2 | +16.3 | 5 / 5 | 0.486 | 0.485 | 0.485 |
| pmlb_215_2dplanes | -888.1 | 0 / 5 | 0.055 | 0.279 | 0.055 |
| pmlb_1028_SWD | +23.0 | 5 / 5 | 0.577 | 0.575 | 0.575 |
| ctr23_QSAR_fish_toxicity | -1.8 | 2 / 5 | 0.408 | 0.430 | 0.426 |
| ctr23_pumadyn32nh | -576.6 | 0 / 5 | 0.317 | 0.829 | 0.317 |
| ctr23_forest_fires | -123.0 | 0 / 5 | 0.950 | 0.982 | 0.950 |
| ctr23_energy_efficiency | -557.3 | 0 / 5 | 0.002 | 0.029 | 0.002 |
| ctr23_red_wine | +1.4 | 4 / 5 | 0.528 | 0.542 | 0.541 |
| ctr23_white_wine | -4.3 | 2 / 5 | 0.697 | 0.711 | 0.710 |
| ctr23_concrete_compressive_strength | -405.6 | 0 / 5 | 0.138 | 0.389 | 0.138 |
| pmlb_574_house_16H | -196.9 | 0 / 5 | 0.519 | 0.708 | 0.519 |
| pmlb_225_puma8NH | -399.7 | 0 / 5 | 0.316 | 0.663 | 0.316 |
| pmlb_1201_BNG_breastTumor | -8.4 | 1 / 5 | 0.923 | 0.974 | 0.942 |
| mean | | | 0.334 | 0.482 | 0.331 |
