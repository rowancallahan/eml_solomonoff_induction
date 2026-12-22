
### suites

**Exact recovery**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd | srbench0 | srbench1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 47/120 | 163/210 | 42/102 | 19/36 | 18/48 | 51/60 | 209/240 | 96/108 | 18/21 | 15/16 |  |  |
| v2_120 | 47/120 | 163/210 | 40/102 | 19/36 | 18/48 | 51/60 | 209/240 | 96/108 | 16/21 | 11/16 |  |  |
| v2_fbadc8b |  |  |  |  |  |  |  |  |  |  | 19/54 | 7/54 |
| autofeat | 5/120 | 5/210 | 0/102 | 0/36 |  | 0/60 | 24/240 |  |  |  |  |  |
| bms | 44/120 | 120/194 | 31/102 | 29/36 | 5/48 | 0/20 | 72/98 | 84/108 | 9/21 | 11/16 | 19/54 | 17/54 |
| boom | 0/120 | 0/210 | 12/102 | 0/36 | 0/48 |  | 0/240 | 0/108 | 3/21 | 0/16 | 1/54 | 1/54 |
| boom_log | 0/120 | 12/210 | 12/102 | 3/36 | 0/48 |  | 57/240 | 62/108 |  |  | 14/54 | 2/54 |
| glm_pairs |  |  |  |  | 0/48 |  |  |  |  |  |  |  |
| gplearn | 0/120 | 29/210 | 1/102 |  | 0/48 |  | 31/240 | 50/108 | 0/21 | 4/16 | 6/54 | 5/54 |
| lasso | 3/120 | 8/210 | 0/102 | 0/36 | 1/48 | 0/60 | 5/240 | 6/108 | 0/21 | 0/16 | 1/54 | 1/54 |
| lasso_log | 0/120 | 10/210 | 2/102 | 3/36 | 0/48 |  | 30/240 | 37/108 |  |  | 2/54 | 2/54 |
| operon |  |  |  | 13/13 |  |  |  |  | 18/21 | 16/16 |  |  |
| operon_bic |  |  |  | 4/13 |  |  |  |  | 5/21 | 3/16 |  |  |
| operon_length |  |  |  | 13/13 |  |  |  |  | 15/21 | 16/16 |  |  |
| operon_old | 14/120 | 19/48 | 28/102 |  |  |  | 97/240 | 56/108 | 3/21 | 15/16 | 14/54 | 7/54 |
| pysr | 57/120 | 147/210 | 31/102 |  | 2/48 | 6/20 | 89/96 | 19/19 | 15/21 | 9/16 | 39/54 | 5/9 |
| pysr_old |  |  |  |  |  |  | 143/240 | 84/108 | 10/21 | 11/16 |  |  |
| pysr_pois |  |  |  |  | 0/48 |  |  |  |  |  |  |  |
| pysr_poisson |  |  |  |  | 0/48 |  |  |  |  |  |  |  |
| sindy | 3/120 | 13/210 | 0/102 | 0/36 |  | 0/60 | 46/240 |  |  |  |  |  |
| sissopp | 16/120 | 37/210 | 2/102 | 3/36 |  | 0/60 | 73/240 | 25/108 | 1/21 | 2/16 |  |  |
| skl |  |  |  |  | 0/48 |  |  |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 3/21 | 0/16 |  |  |
| susier_Lp | 0/120 | 0/210 | 17/102 | 0/36 | 5/48 |  | 0/240 | 0/108 | 3/21 | 0/16 | 1/54 | 1/54 |
| susier_Lp_log | 0/120 | 12/210 | 13/102 | 3/36 | 0/48 |  | 57/240 | 62/108 |  |  | 14/54 | 2/54 |
| susier_pairs | 3/120 | 4/210 | 10/102 | 0/36 | 5/48 | 0/20 | 6/240 | 6/108 | 2/21 | 0/16 | 3/54 | 1/54 |
| susier_pairs_log | 0/120 | 12/210 | 11/102 | 3/36 | 0/48 |  | 34/240 | 41/108 |  |  | 12/54 | 2/54 |

**In-range: median (% of runs < .01 / % > 1)**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd | srbench0 | srbench1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0.008 (57/0) | 0.004 (77/0) | 0.055 (21/0) | 0.012 (47/0) | 0.142 (0/0) | 0.015 (33/3) | 0.004 (78/0) | 0.002 (88/0) | 0.004 (100/0) | 0.006 (69/0) |  |  |
| v2_120 | 0.008 (57/0) | 0.004 (77/0) | 0.056 (18/0) | 0.012 (47/0) | 0.142 (0/0) | 0.015 (33/3) | 0.004 (78/0) | 0.002 (88/0) | 0.005 (90/0) | 0.009 (50/0) |  |  |
| v2_fbadc8b |  |  |  |  |  |  |  |  |  |  | 1.000 (44/0) | 0.016 (46/0) |
| autofeat | 0.038 to 0.073 (10/0) cut 17 | 0.053 to 0.091 (10/0) cut 28 | 0.308 to 1.000 (1/0) cut 10 | 0.016 to 0.032 (25/0) cut 4 |  | 1.000 (0/0) | 0.067 to 0.122 (12/0) cut 40 |  |  |  |  |  |
| bms | 0.013 (44/0) | 0.006 (62/0) n=194 | 0.084 (16/1) | 0.004 (78/0) | 0.238 (0/0) | 1.000 (0/0) n=20 | 0.002 (83/0) n=98 | 2e-4 (87/0) | 0.012 (43/0) | 0.001 (62/0) | 0.001 (56/0) | 0.012 (50/0) |
| boom | 0.212 (0/6) | 0.370 (0/10) | 0.246 (4/1) | 0.307 (0/0) | 0.398 (0/0) |  | 0.384 (0/7) | 0.350 (0/0) | 0.171 (14/0) | 0.294 (0/0) | 0.506 (2/17) | 0.506 (2/17) |
| boom_log | 0.153 (2/5) | 0.864 (1/0) | 0.801 (6/1) | 1.000 (6/0) | 1.000 (0/0) |  | 0.320 (12/4) | 0.007 (54/11) |  |  | 0.291 (26/2) | 0.414 (20/2) |
| glm_pairs |  |  |  |  | 0.191 to 0.486 (0/0) cut 12 |  |  |  |  |  |  |  |
| gplearn | 0.148 (2/6) | 0.132 (6/0) | 0.243 (0/11) |  | 0.347 (0/2) |  | 0.114 (10/0) | 0.017 to 0.034 (46/0) cut 3 | 0.176 (0/0) cut 1 | 0.249 (25/0) | 0.154 (11/4) | 0.130 (9/4) |
| lasso | 0.159 (2/4) | 0.248 (7/6) | 0.044 to 1.000 (0/0) cut 47 | 0.243 (0/0) | 0.248 to 0.384 (0/0) cut 10 | 1.000 (0/12) cut 25 | 0.301 (2/6) | 0.205 (6/0) | 0.010 to 0.090 (19/0) cut 6 | 0 to 1.000 (0/0) cut 16 | 0.309 (6/9) cut 3 | 0.309 (6/9) cut 3 |
| lasso_log | 0.135 (2/6) | 0.864 (2/1) | 0.609 to 1.000 (2/1) cut 24 | 1.000 (8/0) | 1.000 (0/0) |  | 0.274 (12/4) | 0.009 (52/11) |  |  | 0.095 to 0.416 (15/2) cut 5 | 0.322 to 1.000 (19/2) cut 3 |
| operon |  |  |  | 0.003 (92/0) n=13 |  |  |  |  | 0.005 (67/0) | 0.006 (69/0) |  |  |
| operon_bic |  |  |  | 0.007 (62/0) n=13 |  |  |  |  | 0.016 (33/5) | 0.013 (31/0) |  |  |
| operon_length |  |  |  | 0.003 (92/0) n=13 |  |  |  |  | 0.005 (71/0) | 0.006 (69/0) |  |  |
| operon_old | 0.047 (14/5) | 0.035 (38/0) n=48 | 0.089 (7/0) |  |  |  | 0.050 (35/0) | 0.004 (56/0) | 0.032 (10/0) | 0.006 (62/0) | 0.011 (50/2) | 0.035 (44/2) |
| pysr | 0.011 (48/0) | 0.004 (69/0) | 0.071 (24/0) |  | 0.575 (0/8) | 0.459 (0/0) n=20 | 0.001 (93/0) n=96 | 0 (100/0) n=19 | 0.006 (57/0) | 0 (56/0) | 2e-8 (93/0) | 7e-4 (78/0) n=9 |
| pysr_old |  |  |  |  |  |  | 0.003 (66/0) | 3e-4 (83/0) | 0.022 (43/0) | 0 (69/0) |  |  |
| pysr_pois |  |  |  |  | 0.469 (0/0) |  |  |  |  |  |  |  |
| pysr_poisson |  |  |  |  | 0.554 (0/6) |  |  |  |  |  |  |  |
| sindy | 0 to 1.000 (17/0) cut 67 | 6e-4 to 0.764 (17/0) cut 103 | 0 to 1.000 (5/7) cut 68 | 0.004 (86/0) |  | 1.000 (0/0) | 0.026 (24/1) |  |  |  |  |  |
| sissopp | 0.014 (39/0) | 0.021 (34/0) | 0.190 (7/1) | 0.522 (25/0) |  | 1.000 (0/0) | 0.018 (38/0) | 0.004 (69/0) | 0.006 (71/0) | 0.016 (31/0) |  |  |
| skl |  |  |  |  | 0.244 to 0.438 (0/0) cut 12 |  |  |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 0.171 (14/0) | 0.294 (0/0) |  |  |
| susier_Lp | 0.212 (0/6) | 0.370 (0/10) | 0.255 (5/0) | 0.307 (0/0) | 0.381 (0/0) |  | 0.384 (0/6) | 0.349 (0/0) | 0.171 (14/0) | 0.294 (0/0) | 0.506 (2/15) | 0.505 (2/15) |
| susier_Lp_log | 0.154 (2/6) | 0.866 (1/0) | 0.760 (6/1) | 1.000 (6/0) | 1.000 (0/0) |  | 0.319 (12/4) | 0.007 (54/11) |  |  | 0.290 (26/2) | 0.413 (20/2) |
| susier_pairs | 0.159 (2/6) | 0.249 (7/6) | 0.307 (4/0) | 0.243 (0/0) | 0.353 (0/2) | 1.000 (0/0) n=20 | 0.308 (2/6) | 0.229 (6/0) | 0.088 (29/0) | 0.139 (12/0) | 0.352 (6/13) | 0.339 (6/13) |
| susier_pairs_log | 0.135 (2/6) | 0.866 (1/1) | 1.000 (5/3) | 1.000 (6/0) | 1.000 (0/0) |  | 0.280 (12/4) | 0.007 (54/11) |  |  | 0.190 (20/2) | 0.345 (17/2) |

**Extrapolation: median (% < .01 / % > 1)**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd | srbench0 | srbench1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0.010 (50/2) | 0.002 (76/1) | 0.054 (18/2) | 0.096 (28/8) | 0.275 (0/23) | 0.026 (30/2) | 0.004 (72/0) | 0.001 (86/0) | 0.003 (71/0) | 0.004 (69/0) |  |  |
| v2_120 | 0.010 (50/2) | 0.002 (76/1) | 0.070 (16/2) | 0.096 (28/8) | 0.275 (0/23) | 0.026 (30/2) | 0.004 (72/0) | 0.001 (86/0) | 0.003 (62/0) | 0.010 (50/0) |  |  |
| v2_fbadc8b |  |  |  |  |  |  |  |  |  |  | 1.000 (41/2) | 0.074 (43/2) |
| autofeat | 0.120 to 0.308 (7/18) cut 17 | 0.588 to 1.000 (8/41) cut 28 | 1.000 (1/18) cut 10 | 0.137 to 0.188 (0/19) cut 4 |  | 1.000 (0/0) | 0.297 to 0.699 (8/28) cut 40 |  |  |  |  |  |
| bms | 0.020 (38/6) | 0.005 (64/8) n=194 | 0.133 (19/13) | 0.135 (44/19) | 0.561 (0/23) | 1.000 (0/0) n=20 | 0.002 (76/1) n=98 | 2e-4 (81/1) | 0.047 (33/0) | 0.001 (62/6) | 0.005 (52/7) | 0.021 (46/20) |
| boom | 0.229 (2/5) | 0.798 (0/35) | 0.289 (2/19) | 0.773 (0/33) | 0.661 (0/25) |  | 0.608 (0/42) | 0.404 (0/27) | 0.176 (14/14) | 0.269 (0/12) | 0.592 (4/24) | 0.591 (4/24) |
| boom_log | 0.218 (3/10) | 1.000 (3/6) | 1.000 (6/8) | 1.000 (6/3) | 1.000 (0/0) |  | 0.665 (8/18) | 0.012 (49/0) |  |  | 0.327 (31/2) | 0.380 (19/0) |
| glm_pairs |  |  |  |  | 0.326 to 1.000 (0/29) cut 12 |  |  |  |  |  |  |  |
| gplearn | 0.202 (0/14) | 0.270 (4/14) | 0.455 (1/30) |  | 0.774 (0/21) |  | 0.254 (10/20) | 0.025 to 0.042 (46/4) cut 3 | 0.356 (0/10) cut 1 | 0.155 (25/0) | 0.272 (15/11) | 0.264 (11/13) |
| lasso | 0.233 (2/8) | 0.814 (7/40) | 0.066 to 1.000 (0/14) cut 47 | 0.764 (0/25) | 0.558 to 0.983 (0/29) cut 10 | 1.000 (0/10) cut 25 | 0.822 (2/45) | 0.295 (6/28) | 0.025 to 0.204 (14/5) cut 6 | 0 to 1.000 (0/0) cut 16 | 0.578 to 0.748 (7/33) cut 3 | 0.571 to 0.749 (7/33) cut 3 |
| lasso_log | 0.298 (1/9) | 1.000 (1/10) | 0.709 to 1.000 (3/3) cut 24 | 1.000 (6/3) | 1.000 (0/0) |  | 0.777 (10/18) | 0.022 (31/3) |  |  | 0.305 to 0.973 (15/6) cut 5 | 1.000 (11/4) cut 3 |
| operon |  |  |  | 0.121 (46/0) n=13 |  |  |  |  | 0.004 (67/0) | 0.003 (81/0) |  |  |
| operon_bic |  |  |  | 0.047 (31/15) n=13 |  |  |  |  | 0.007 (52/0) | 0.006 (69/0) |  |  |
| operon_length |  |  |  | 0.041 (46/0) n=13 |  |  |  |  | 0.006 (67/0) | 0.003 (81/0) |  |  |
| operon_old | 0.067 (22/3) | 0.071 (31/2) n=48 | 0.099 (10/14) |  |  |  | 0.046 (36/22) | 0.004 (53/12) | 0.136 (10/0) | 0.003 (75/0) | 0.030 (48/19) | 0.030 (44/19) |
| pysr | 0.011 (48/2) | 0.004 (68/2) | 0.097 (18/9) |  | 0.693 (0/31) | 0.525 (0/30) n=20 | 0.001 (94/0) n=96 | 0 (95/0) n=19 | 0.005 (52/0) | 0 (56/0) | 1e-8 (85/2) | 6e-4 (78/0) n=9 |
| pysr_old |  |  |  |  |  |  | 0.005 (58/2) | 3e-4 (83/0) | 0.014 (38/0) | 0 (62/0) |  |  |
| pysr_pois |  |  |  |  | 0.717 (0/33) |  |  |  |  |  |  |  |
| pysr_poisson |  |  |  |  | 0.751 (0/31) |  |  |  |  |  |  |  |
| sindy | 0 to 1.000 (5/13) cut 67 | 6e-4 to 1.000 (7/25) cut 103 | 0 to 1.000 (1/12) cut 68 | 0.100 (11/19) |  | 1.000 (0/0) | 1.247 (5/55) |  |  |  |  |  |
| sissopp | 0.045 (28/10) | 0.072 (25/27) | 1.000 (5/16) | 0.688 (8/0) |  | 1.000 (0/0) | 0.059 (28/16) | 0.018 (39/13) | 0.009 (52/0) | 0.018 (38/0) |  |  |
| skl |  |  |  |  | 0.260 to 0.962 (0/25) cut 12 |  |  |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 0.175 (14/14) | 0.269 (0/12) |  |  |
| susier_Lp | 0.238 (2/5) | 0.791 (0/34) | 0.298 (6/19) | 0.772 (0/33) | 0.533 (0/25) |  | 0.560 (0/40) | 0.405 (0/26) | 0.176 (14/14) | 0.270 (0/12) | 0.554 (4/24) | 0.551 (4/24) |
| susier_Lp_log | 0.219 (4/11) | 1.000 (3/6) | 1.000 (6/8) | 1.000 (6/3) | 1.000 (0/0) |  | 0.669 (8/18) | 0.012 (48/0) |  |  | 0.315 (31/2) | 0.381 (19/0) |
| susier_pairs | 0.203 (2/5) | 0.813 (6/39) | 0.531 (4/18) | 0.765 (0/33) | 0.696 (0/35) | 1.000 (0/0) n=20 | 0.764 (2/42) | 0.299 (6/27) | 0.178 (29/29) | 0.242 (12/12) | 0.705 (6/35) | 0.616 (7/33) |
| susier_pairs_log | 0.297 (0/10) | 1.000 (1/10) | 1.000 (4/8) | 1.000 (6/3) | 1.000 (0/0) |  | 0.768 (8/19) | 0.011 (48/3) |  |  | 0.881 (20/13) | 1.000 (11/7) |

**Capped mean, in-range / extrapolation; failed runs**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd | srbench0 | srbench1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0.02 / 0.08; 0/0 | 0.01 / 0.04; 0/1 | 0.22 / 0.28; 18/18 | 0.02 / 0.27; 0/0 | 0.23 / 0.42; 0/0 | 0.12 / 0.14; 0/0 | 0.01 / 0.02; 1/0 | 0.01 / 0.02; 0/0 | 0.00 / 0.01; 0/0 | 0.01 / 0.01; 0/0 |  |  |
| v2_120 | 0.04 / 0.09; 3/3 | 0.01 / 0.05; 1/2 | 0.25 / 0.31; 21/21 | 0.02 / 0.27; 0/0 | 0.23 / 0.42; 0/0 | 0.12 / 0.14; 0/0 | 0.01 / 0.02; 1/0 | 0.01 / 0.02; 0/0 | 0.10 / 0.10; 2/2 | 0.26 / 0.26; 4/4 |  |  |
| v2_fbadc8b |  |  |  |  |  |  |  |  |  |  | 0.54 / 0.56; 29/29 | 0.41 / 0.45; 22/22 |
| autofeat | 0.27 / 0.49; 0/0 | 0.34 / 0.66; 0/0 | 0.60 / 0.79; 43/43 | 0.17 / 0.41; 0/0 |  | 1.00 / 1.00; 60/60 | 0.31 / 0.61; 0/0 |  |  |  |  |  |
| bms | 0.04 / 0.12; 0/0 | 0.07 / 0.15; 3/3 | 0.18 / 0.30; 0/0 | 0.01 / 0.32; 0/0 | 0.31 / 0.54; 0/2 | 1.00 / 1.00; 20/20 | 0.03 / 0.05; 1/0 | 0.01 / 0.02; 0/0 | 0.07 / 0.13; 1/1 | 0.07 / 0.10; 0/0 | 0.12 / 0.24; 0/0 | 0.13 / 0.28; 0/0 |
| boom | 0.32 / 0.32; 0/0 | 0.50 / 0.64; 0/0 | 0.31 / 0.40; 0/0 | 0.39 / 0.70; 0/0 | 0.40 / 0.58; 0/0 |  | 0.42 / 0.61; 0/0 | 0.37 / 0.49; 0/0 | 0.23 / 0.37; 0/0 | 0.32 / 0.38; 0/0 | 0.54 / 0.59; 0/0 | 0.54 / 0.59; 0/0 |
| boom_log | 0.30 / 0.35; 3/3 | 0.64 / 0.64; 97/97 | 0.62 / 0.64; 45/45 | 0.76 / 0.79; 24/24 | 1.00 / 1.00; 48/48 |  | 0.47 / 0.55; 65/65 | 0.23 / 0.20; 10/10 |  |  | 0.46 / 0.46; 19/19 | 0.52 / 0.52; 24/24 |
| glm_pairs |  |  |  |  | 0.51 / 0.69; 0/0 |  |  |  |  |  |  |  |
| gplearn | 0.24 / 0.37; 0/0 | 0.17 / 0.38; 4/2 | 0.40 / 0.55; 2/0 |  | 0.39 / 0.70; 0/1 |  | 0.16 / 0.41; 0/0 | 0.14 / 0.20; 0/0 | 0.20 / 0.47; 0/0 | 0.22 / 0.24; 0/0 | 0.25 / 0.44; 2/2 | 0.26 / 0.44; 4/4 |
| lasso | 0.27 / 0.32; 0/0 | 0.41 / 0.62; 0/0 | 0.68 / 0.76; 6/6 | 0.37 / 0.64; 0/0 | 0.47 / 0.74; 0/0 | 0.98 / 0.98; 20/20 | 0.34 / 0.63; 0/0 | 0.26 / 0.48; 0/0 | 0.35 / 0.50; 0/0 | 1.00 / 1.00; 0/0 | 0.44 / 0.61; 0/0 | 0.44 / 0.61; 0/0 |
| lasso_log | 0.27 / 0.38; 3/3 | 0.61 / 0.70; 97/97 | 0.77 / 0.79; 45/45 | 0.75 / 0.80; 24/24 | 1.00 / 1.00; 48/48 |  | 0.46 / 0.62; 65/65 | 0.23 / 0.24; 10/10 |  |  | 0.52 / 0.59; 19/19 | 0.55 / 0.62; 24/24 |
| operon |  |  |  | 0.00 / 0.12; 0/0 |  |  |  |  | 0.01 / 0.02; 0/0 | 0.01 / 0.01; 0/0 |  |  |
| operon_bic |  |  |  | 0.01 / 0.28; 0/0 |  |  |  |  | 0.07 / 0.02; 0/0 | 0.01 / 0.04; 0/0 |  |  |
| operon_length |  |  |  | 0.00 / 0.16; 0/0 |  |  |  |  | 0.01 / 0.02; 0/0 | 0.01 / 0.01; 0/0 |  |  |
| operon_old | 0.20 / 0.23; 0/0 | 0.06 / 0.14; 0/0 | 0.14 / 0.27; 0/0 |  |  |  | 0.20 / 0.31; 0/0 | 0.17 / 0.23; 0/0 | 0.04 / 0.12; 0/0 | 0.01 / 0.01; 0/0 | 0.16 / 0.25; 0/0 | 0.21 / 0.29; 2/2 |
| pysr | 0.04 / 0.11; 0/1 | 0.01 / 0.06; 0/1 | 0.12 / 0.27; 2/4 |  | 0.59 / 0.65; 0/0 | 0.46 / 0.55; 0/0 | 0.00 / 0.01; 0/0 | 0.00 / 0.00; 0/0 | 0.02 / 0.05; 0/0 | 0.03 / 0.01; 0/0 | 0.02 / 0.05; 1/1 | 0.01 / 0.01; 0/0 |
| pysr_old |  |  |  |  |  |  | 0.02 / 0.10; 0/1 | 0.01 / 0.01; 0/0 | 0.02 / 0.07; 0/0 | 0.03 / 0.01; 0/0 |  |  |
| pysr_pois |  |  |  |  | 0.46 / 0.74; 0/0 |  |  |  |  |  |  |  |
| pysr_poisson |  |  |  |  | 0.50 / 0.70; 1/2 |  |  |  |  |  |  |  |
| sindy | 0.59 / 0.76; 0/0 | 0.53 / 0.79; 0/0 | 0.89 / 0.94; 13/13 | 0.01 / 0.32; 0/0 |  | 1.00 / 1.00; 60/60 | 0.07 / 0.68; 0/0 |  |  |  |  |  |
| sissopp | 0.05 / 0.18; 0/0 | 0.16 / 0.38; 6/6 | 0.49 / 0.66; 43/43 | 0.51 / 0.57; 18/18 |  | 1.00 / 1.00; 60/60 | 0.05 / 0.26; 0/0 | 0.02 / 0.19; 0/0 | 0.01 / 0.03; 0/0 | 0.02 / 0.04; 0/0 |  |  |
| skl |  |  |  |  | 0.51 / 0.68; 0/0 |  |  |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 0.22 / 0.37; 0/0 | 0.32 / 0.39; 0/0 |  |  |
| susier_Lp | 0.32 / 0.32; 0/0 | 0.50 / 0.64; 0/0 | 0.31 / 0.41; 0/0 | 0.39 / 0.70; 0/0 | 0.38 / 0.56; 0/0 |  | 0.42 / 0.60; 0/0 | 0.37 / 0.49; 0/0 | 0.23 / 0.37; 0/0 | 0.32 / 0.39; 0/0 | 0.54 / 0.58; 0/0 | 0.54 / 0.58; 0/0 |
| susier_Lp_log | 0.30 / 0.35; 3/3 | 0.64 / 0.64; 97/97 | 0.62 / 0.64; 45/45 | 0.76 / 0.79; 24/24 | 1.00 / 1.00; 48/48 |  | 0.47 / 0.55; 65/65 | 0.23 / 0.21; 10/10 |  |  | 0.46 / 0.46; 19/19 | 0.52 / 0.52; 24/24 |
| susier_pairs | 0.28 / 0.31; 0/0 | 0.42 / 0.61; 0/0 | 0.44 / 0.56; 17/17 | 0.37 / 0.65; 0/0 | 0.35 / 0.66; 0/0 | 1.00 / 1.00; 20/20 | 0.36 / 0.64; 0/0 | 0.28 / 0.48; 0/0 | 0.18 / 0.45; 0/0 | 0.17 / 0.33; 0/0 | 0.44 / 0.59; 0/0 | 0.43 / 0.58; 0/0 |
| susier_pairs_log | 0.27 / 0.39; 3/3 | 0.62 / 0.69; 97/97 | 0.71 / 0.73; 56/56 | 0.74 / 0.77; 24/24 | 1.00 / 1.00; 48/48 |  | 0.46 / 0.62; 65/65 | 0.23 / 0.23; 10/10 |  |  | 0.45 / 0.58; 19/19 | 0.52 / 0.63; 24/24 |

**Same runs, in-range: v2 better / worse**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd | srbench0 | srbench1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0/0 of 120 | 0/0 of 210 | 0/0 of 102 | 0/0 of 36 | 0/0 of 48 | 0/0 of 60 | 0/0 of 240 | 0/0 of 108 | 0/0 of 21 | 0/0 of 16 |  |  |
| v2_120 | 3/0 of 120 | 1/0 of 210 | 3/0 of 102 | 0/0 of 36 | 0/0 of 48 | 0/0 of 60 | 0/0 of 240 | 0/0 of 108 | 2/0 of 21 | 4/0 of 16 |  |  |
| v2_fbadc8b |  |  |  |  |  |  |  |  |  |  | 0/0 of 0 | 0/0 of 0 |
| autofeat | 92/2 of 103 | 165/1 of 182 | 74/1 of 92 | 18/7 of 32 |  | 56/0 of 60 | 177/2 of 200 |  |  |  |  |  |
| bms | 52/39 of 120 | 62/48 of 194 | 48/36 of 102 | 6/27 of 36 | 28/9 of 48 | 16/0 of 20 | 21/33 of 98 | 18/40 of 108 | 15/1 of 21 | 5/7 of 16 | 0/0 of 0 | 0/0 of 0 |
| boom | 120/0 of 120 | 210/0 of 210 | 61/18 of 102 | 33/0 of 36 | 36/4 of 48 |  | 239/1 of 240 | 108/0 of 108 | 18/0 of 21 | 16/0 of 16 | 0/0 of 0 | 0/0 of 0 |
| boom_log | 120/0 of 120 | 208/0 of 210 | 77/16 of 102 | 35/0 of 36 | 48/0 of 48 |  | 229/5 of 240 | 58/2 of 108 |  |  | 0/0 of 0 | 0/0 of 0 |
| glm_pairs |  |  |  |  | 30/3 of 36 |  |  |  |  |  |  |  |
| gplearn | 120/0 of 120 | 201/2 of 210 | 80/17 of 102 |  | 40/5 of 48 |  | 217/17 of 240 | 55/31 of 105 | 20/0 of 20 | 12/3 of 16 | 0/0 of 0 | 0/0 of 0 |
| lasso | 117/1 of 120 | 208/0 of 210 | 49/0 of 55 | 33/0 of 36 | 28/5 of 38 | 31/0 of 35 | 233/2 of 240 | 103/0 of 108 | 15/0 of 15 | 0/0 of 0 | 0/0 of 0 | 0/0 of 0 |
| lasso_log | 120/0 of 120 | 207/0 of 210 | 68/3 of 78 | 35/0 of 36 | 48/0 of 48 |  | 232/4 of 240 | 91/3 of 108 |  |  | 0/0 of 0 | 0/0 of 0 |
| operon |  |  |  | 0/13 of 13 |  |  |  |  | 7/0 of 21 | 2/0 of 16 |  |  |
| operon_bic |  |  |  | 1/11 of 13 |  |  |  |  | 15/0 of 21 | 13/0 of 16 |  |  |
| operon_length |  |  |  | 0/13 of 13 |  |  |  |  | 6/1 of 21 | 2/0 of 16 |  |  |
| operon_old | 103/4 of 120 | 31/0 of 48 | 56/21 of 102 |  |  |  | 151/23 of 240 | 58/7 of 108 | 19/0 of 21 | 5/0 of 16 | 0/0 of 0 | 0/0 of 0 |
| pysr | 56/44 of 120 | 65/64 of 210 | 55/30 of 102 |  | 45/1 of 48 | 20/0 of 20 | 7/58 of 96 | 3/8 of 19 | 12/3 of 21 | 7/8 of 16 | 0/0 of 0 | 0/0 of 0 |
| pysr_old |  |  |  |  |  |  | 86/73 of 240 | 21/36 of 108 | 15/2 of 21 | 5/9 of 16 |  |  |
| pysr_pois |  |  |  |  | 41/6 of 48 |  |  |  |  |  |  |  |
| pysr_poisson |  |  |  |  | 41/3 of 48 |  |  |  |  |  |  |  |
| sindy | 24/19 of 53 | 83/6 of 107 | 23/4 of 34 | 9/25 of 36 |  | 56/0 of 60 | 216/6 of 240 |  |  |  |  |  |
| sissopp | 69/30 of 120 | 152/12 of 210 | 72/7 of 102 | 30/3 of 36 |  | 56/0 of 60 | 176/14 of 240 | 58/10 of 108 | 13/3 of 21 | 16/0 of 16 |  |  |
| skl |  |  |  |  | 26/6 of 36 |  |  |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 18/0 of 21 | 16/0 of 16 |  |  |
| susier_Lp | 120/0 of 120 | 210/0 of 210 | 58/21 of 102 | 33/0 of 36 | 32/5 of 48 |  | 239/1 of 240 | 108/0 of 108 | 18/0 of 21 | 16/0 of 16 | 0/0 of 0 | 0/0 of 0 |
| susier_Lp_log | 120/0 of 120 | 208/0 of 210 | 76/15 of 102 | 35/0 of 36 | 48/0 of 48 |  | 227/5 of 240 | 57/1 of 108 |  |  | 0/0 of 0 | 0/0 of 0 |
| susier_pairs | 117/0 of 120 | 197/0 of 210 | 69/11 of 102 | 33/0 of 36 | 32/5 of 48 | 20/0 of 20 | 233/1 of 240 | 102/0 of 108 | 15/0 of 21 | 12/0 of 16 | 0/0 of 0 | 0/0 of 0 |
| susier_pairs_log | 120/0 of 120 | 208/0 of 210 | 76/8 of 102 | 35/0 of 36 | 48/0 of 48 |  | 224/5 of 240 | 59/2 of 108 |  |  | 0/0 of 0 | 0/0 of 0 |

**Same runs, extrapolation: v2 better / worse**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd | srbench0 | srbench1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0/0 of 120 | 0/0 of 210 | 0/0 of 102 | 0/0 of 36 | 0/0 of 48 | 0/0 of 60 | 0/0 of 240 | 0/0 of 108 | 0/0 of 21 | 0/0 of 16 |  |  |
| v2_120 | 2/1 of 120 | 1/0 of 210 | 3/0 of 102 | 0/0 of 36 | 0/0 of 48 | 0/0 of 60 | 0/0 of 240 | 0/0 of 108 | 2/0 of 21 | 4/0 of 16 |  |  |
| v2_fbadc8b |  |  |  |  |  |  |  |  |  |  | 0/0 of 0 | 0/0 of 0 |
| autofeat | 88/7 of 103 | 162/11 of 182 | 71/4 of 92 | 18/8 of 32 |  | 55/0 of 60 | 178/4 of 200 |  |  |  |  |  |
| bms | 53/43 of 120 | 75/48 of 194 | 57/29 of 102 | 13/21 of 36 | 28/16 of 48 | 15/0 of 20 | 26/33 of 98 | 22/40 of 108 | 17/3 of 21 | 5/8 of 16 | 0/0 of 0 | 0/0 of 0 |
| boom | 113/6 of 120 | 199/8 of 210 | 63/24 of 102 | 31/2 of 36 | 26/16 of 48 |  | 239/1 of 240 | 108/0 of 108 | 18/0 of 21 | 16/0 of 16 | 0/0 of 0 | 0/0 of 0 |
| boom_log | 110/8 of 120 | 199/7 of 210 | 78/17 of 102 | 33/2 of 36 | 37/9 of 48 |  | 232/4 of 240 | 74/5 of 108 |  |  | 0/0 of 0 | 0/0 of 0 |
| glm_pairs |  |  |  |  | 30/5 of 36 |  |  |  |  |  |  |  |
| gplearn | 106/13 of 120 | 193/11 of 210 | 83/19 of 102 |  | 35/11 of 48 |  | 211/17 of 240 | 55/26 of 105 | 20/0 of 20 | 12/3 of 16 | 0/0 of 0 | 0/0 of 0 |
| lasso | 108/7 of 120 | 196/8 of 210 | 47/3 of 55 | 31/2 of 36 | 29/5 of 38 | 30/1 of 35 | 234/2 of 240 | 104/1 of 108 | 14/0 of 15 | 0/0 of 0 | 0/0 of 0 | 0/0 of 0 |
| lasso_log | 111/6 of 120 | 203/6 of 210 | 63/9 of 78 | 32/2 of 36 | 37/9 of 48 |  | 232/2 of 240 | 95/5 of 108 |  |  | 0/0 of 0 | 0/0 of 0 |
| operon |  |  |  | 2/11 of 13 |  |  |  |  | 7/3 of 21 | 0/2 of 16 |  |  |
| operon_bic |  |  |  | 5/7 of 13 |  |  |  |  | 12/3 of 21 | 8/2 of 16 |  |  |
| operon_length |  |  |  | 2/10 of 13 |  |  |  |  | 6/4 of 21 | 0/2 of 16 |  |  |
| operon_old | 92/14 of 120 | 35/0 of 48 | 50/30 of 102 |  |  |  | 148/29 of 240 | 55/10 of 108 | 19/0 of 21 | 2/3 of 16 | 0/0 of 0 | 0/0 of 0 |
| pysr | 54/44 of 120 | 69/64 of 210 | 48/37 of 102 |  | 31/12 of 48 | 19/0 of 20 | 9/46 of 96 | 2/7 of 19 | 11/7 of 21 | 6/7 of 16 | 0/0 of 0 | 0/0 of 0 |
| pysr_old |  |  |  |  |  |  | 90/75 of 240 | 18/40 of 108 | 15/4 of 21 | 5/9 of 16 |  |  |
| pysr_pois |  |  |  |  | 35/9 of 48 |  |  |  |  |  |  |  |
| pysr_poisson |  |  |  |  | 32/10 of 48 |  |  |  |  |  |  |  |
| sindy | 43/6 of 53 | 93/3 of 107 | 26/1 of 34 | 18/17 of 36 |  | 55/0 of 60 | 226/3 of 240 |  |  |  |  |  |
| sissopp | 67/35 of 120 | 156/15 of 210 | 71/10 of 102 | 25/7 of 36 |  | 55/0 of 60 | 175/21 of 240 | 69/9 of 108 | 10/7 of 21 | 10/2 of 16 |  |  |
| skl |  |  |  |  | 22/9 of 36 |  |  |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 18/0 of 21 | 16/0 of 16 |  |  |
| susier_Lp | 113/6 of 120 | 199/8 of 210 | 56/23 of 102 | 31/2 of 36 | 25/17 of 48 |  | 239/1 of 240 | 108/0 of 108 | 18/0 of 21 | 16/0 of 16 | 0/0 of 0 | 0/0 of 0 |
| susier_Lp_log | 109/8 of 120 | 201/7 of 210 | 77/16 of 102 | 33/2 of 36 | 37/9 of 48 |  | 229/7 of 240 | 74/5 of 108 |  |  | 0/0 of 0 | 0/0 of 0 |
| susier_pairs | 110/6 of 120 | 194/5 of 210 | 70/10 of 102 | 31/2 of 36 | 27/12 of 48 | 20/0 of 20 | 233/0 of 240 | 102/0 of 108 | 17/1 of 21 | 14/1 of 16 | 0/0 of 0 | 0/0 of 0 |
| susier_pairs_log | 113/6 of 120 | 202/6 of 210 | 75/10 of 102 | 33/2 of 36 | 37/9 of 48 |  | 232/6 of 240 | 72/5 of 108 |  |  | 0/0 of 0 | 0/0 of 0 |

### random, by family (17 each)

**Exact recovery**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 8/17 | 15/17 | 0/17 | 1/17 | 9/17 | 9/17 |
| v2_120 | 7/17 | 15/17 | 0/17 | 1/17 | 8/17 | 9/17 |
| autofeat | 0/17 | 0/17 | 0/17 | 0/17 | 0/17 | 0/17 |
| bms | 6/17 | 10/17 | 0/17 | 1/17 | 14/17 | 0/17 |
| boom | 0/17 | 12/17 | 0/17 | 0/17 | 0/17 | 0/17 |
| boom_log | 1/17 | 0/17 | 0/17 | 0/17 | 11/17 | 0/17 |
| gplearn | 0/17 | 0/17 | 0/17 | 0/17 | 1/17 | 0/17 |
| lasso | 0/17 | 0/17 | 0/17 | 0/17 | 0/17 | 0/17 |
| lasso_log | 0/17 | 0/17 | 0/17 | 0/17 | 2/17 | 0/17 |
| operon_old | 4/17 | 10/17 | 4/17 | 0/17 | 5/17 | 5/17 |
| pysr | 7/17 | 9/17 | 1/17 | 0/17 | 11/17 | 3/17 |
| sindy | 0/17 | 0/17 | 0/17 | 0/17 | 0/17 | 0/17 |
| sissopp | 0/17 | 1/17 | 1/17 | 0/17 | 0/17 | 0/17 |
| susier_Lp | 0/17 | 16/17 | 0/17 | 0/17 | 1/17 | 0/17 |
| susier_Lp_log | 1/17 | 0/17 | 0/17 | 0/17 | 12/17 | 0/17 |
| susier_pairs | 0/17 | 9/17 | 0/17 | 0/17 | 1/17 | 0/17 |
| susier_pairs_log | 1/17 | 0/17 | 0/17 | 0/17 | 10/17 | 0/17 |

**In-range: median (% of runs < .01 / % > 1)**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0.021 (24/0) | 0.055 (24/0) | 0.238 (6/0) | 0.046 (29/0) | 0.039 (29/0) | 0.038 (12/0) |
| v2_120 | 0.031 (12/0) | 0.055 (24/0) | 0.238 (6/0) | 0.046 (29/0) | 0.119 (24/0) | 0.038 (12/0) |
| autofeat | 0.130 to 0.162 (0/0) cut 2 | 1.000 (6/0) cut 1 | 1.000 (0/0) cut 2 | 1.000 (0/0) cut 2 | 0.392 to 1.000 (0/0) cut 1 | 0.298 to 0.390 (0/0) cut 2 |
| bms | 0.052 (24/0) | 0.060 (6/0) | 0.432 (0/6) | 0.056 (12/0) | 0.009 (53/0) | 0.148 (0/0) |
| boom | 0.290 (0/0) | 0.055 (18/0) | 0.282 (0/0) | 0.069 (6/0) | 0.379 (0/6) | 0.520 (0/0) |
| boom_log | 0.358 (0/6) | 1.000 (0/0) | 0.751 (0/0) | 1.000 (0/0) | 0.025 (35/0) | 1.000 (0/0) |
| gplearn | 0.193 (0/18) | 0.376 (0/12) | 0.742 (0/18) | 0.134 (0/6) | 0.164 (0/6) | 0.427 (0/6) |
| lasso | 0.241 (0/0) | 0 to 1.000 (0/0) cut 12 | 0.034 to 1.000 (0/0) cut 8 | 0 to 1.000 (0/0) cut 11 | 0 to 1.000 (0/0) cut 11 | 0.514 to 0.815 (0/0) cut 5 |
| lasso_log | 0.288 to 0.477 (0/6) cut 2 | 1.000 (0/0) cut 3 | 0.146 to 1.000 (0/0) cut 8 | 1.000 (0/0) cut 3 | 0.026 to 0.221 (12/0) cut 4 | 1.000 (0/0) cut 4 |
| operon_old | 0.084 (12/0) | 0.075 (6/0) | 0.103 (6/0) | 0.133 (0/0) | 0.062 (12/0) | 0.075 (6/0) |
| pysr | 0.072 (24/0) | 0.098 (18/0) | 0.170 (12/0) | 0.039 (29/0) | 0.015 (41/0) | 0.067 (18/0) |
| sindy | 0 to 1.000 (12/0) cut 14 | 0 to 1.000 (0/24) cut 11 | 0 to 1.000 (0/0) cut 11 | 0 to 1.000 (12/6) cut 9 | 0 to 1.000 (0/6) cut 12 | 0 to 1.000 (6/6) cut 11 |
| sissopp | 0.041 (18/0) | 1.000 (6/0) | 1.000 (6/6) | 1.000 (12/0) | 0.253 (0/0) | 0.139 (0/0) |
| susier_Lp | 0.294 (0/0) | 0.044 (24/0) | 0.284 (0/0) | 0.069 (6/0) | 0.379 (0/0) | 0.519 (0/0) |
| susier_Lp_log | 0.358 (0/6) | 1.000 (0/0) | 0.741 (0/0) | 1.000 (0/0) | 0.023 (35/0) | 1.000 (0/0) |
| susier_pairs | 0.266 (0/0) | 0.076 (24/0) | 0.564 (0/0) | 0.226 (0/0) | 0.339 (0/0) | 0.581 (0/0) |
| susier_pairs_log | 0.327 (0/6) | 1.000 (0/6) | 1.000 (0/6) | 1.000 (0/0) | 0.090 (29/0) | 1.000 (0/0) |

**Extrapolation: median (% < .01 / % > 1)**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0.018 (35/0) | 0.071 (24/6) | 0.393 (0/0) | 0.032 (6/0) | 0.069 (29/6) | 0.075 (12/0) |
| v2_120 | 0.025 (29/0) | 0.071 (24/6) | 0.393 (0/0) | 0.032 (6/0) | 0.201 (24/6) | 0.075 (12/0) |
| autofeat | 0.379 to 1.000 (0/41) cut 2 | 1.000 (6/12) cut 1 | 1.000 (0/12) cut 2 | 1.000 (0/0) cut 2 | 1.000 (0/6) cut 1 | 1.000 (0/35) cut 2 |
| bms | 0.040 (29/0) | 0.092 (12/6) | 0.424 (0/29) | 0.064 (12/0) | 0.007 (59/18) | 0.557 (0/24) |
| boom | 0.291 (0/24) | 0.035 (12/0) | 0.226 (0/24) | 0.193 (0/12) | 0.491 (0/18) | 0.586 (0/35) |
| boom_log | 0.407 (0/6) | 1.000 (0/0) | 1.000 (0/18) | 1.000 (0/12) | 0.020 (35/0) | 1.000 (0/12) |
| gplearn | 0.358 (0/24) | 0.401 (0/24) | 1.532 (0/53) | 0.231 (6/12) | 0.391 (0/24) | 0.774 (0/47) |
| lasso | 0.254 (0/24) | 0 to 1.000 (0/6) cut 12 | 0.047 to 1.000 (0/12) cut 8 | 0 to 1.000 (0/6) cut 11 | 0 to 1.000 (0/6) cut 11 | 0.606 to 1.000 (0/29) cut 5 |
| lasso_log | 0.407 to 0.657 (0/6) cut 2 | 1.000 (0/0) cut 3 | 0.032 to 1.000 (0/6) cut 8 | 1.000 (0/6) cut 3 | 0.040 to 0.125 (18/0) cut 4 | 1.000 (0/0) cut 4 |
| operon_old | 0.101 (6/6) | 0.092 (18/6) | 0.108 (0/12) | 0.101 (0/24) | 0.078 (24/18) | 0.132 (12/18) |
| pysr | 0.062 (24/0) | 0.092 (18/6) | 0.158 (12/12) | 0.045 (6/0) | 0.014 (41/24) | 0.256 (6/12) |
| sindy | 0 to 1.000 (0/6) cut 14 | 0 to 1.000 (0/29) cut 11 | 0 to 1.000 (0/0) cut 11 | 0 to 1.000 (6/12) cut 9 | 0 to 1.000 (0/12) cut 12 | 0 to 1.000 (0/12) cut 11 |
| sissopp | 0.238 (6/29) | 1.000 (12/12) | 1.000 (6/18) | 1.000 (6/0) | 1.000 (0/12) | 1.000 (0/24) |
| susier_Lp | 0.277 (0/24) | 0.036 (29/0) | 0.290 (0/24) | 0.193 (6/12) | 0.493 (0/18) | 0.593 (0/35) |
| susier_Lp_log | 0.406 (0/6) | 1.000 (0/0) | 1.000 (0/18) | 1.000 (0/12) | 0.019 (35/0) | 1.000 (0/12) |
| susier_pairs | 0.240 (0/24) | 0.095 (24/12) | 0.646 (0/18) | 0.701 (0/12) | 0.796 (0/18) | 0.849 (0/24) |
| susier_pairs_log | 0.406 (0/6) | 1.000 (0/6) | 1.000 (0/18) | 1.000 (0/12) | 0.033 (24/0) | 1.000 (0/6) |

**Capped mean, in-range / extrapolation; failed runs**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0.04 / 0.04; 0/0 | 0.07 / 0.12; 0/0 | 0.48 / 0.52; 7/7 | 0.26 / 0.28; 4/4 | 0.34 / 0.41; 5/5 | 0.16 / 0.30; 2/2 |
| v2_120 | 0.16 / 0.16; 2/2 | 0.07 / 0.12; 0/0 | 0.48 / 0.52; 7/7 | 0.26 / 0.28; 4/4 | 0.39 / 0.47; 6/6 | 0.16 / 0.30; 2/2 |
| autofeat | 0.25 / 0.64; 0/0 | 0.68 / 0.80; 10/10 | 0.74 / 0.84; 9/9 | 0.79 / 0.82; 11/11 | 0.59 / 0.68; 8/8 | 0.57 / 0.92; 5/5 |
| bms | 0.09 / 0.14; 0/0 | 0.19 / 0.18; 0/0 | 0.40 / 0.56; 0/0 | 0.10 / 0.11; 0/0 | 0.07 / 0.19; 0/0 | 0.22 / 0.62; 0/0 |
| boom | 0.33 / 0.39; 0/0 | 0.07 / 0.06; 0/0 | 0.35 / 0.42; 0/0 | 0.12 / 0.30; 0/0 | 0.49 / 0.54; 0/0 | 0.50 / 0.67; 0/0 |
| boom_log | 0.52 / 0.51; 4/4 | 0.75 / 0.73; 11/11 | 0.67 / 0.69; 6/6 | 0.78 / 0.86; 12/12 | 0.20 / 0.21; 3/3 | 0.82 / 0.85; 9/9 |
| gplearn | 0.33 / 0.53; 0/0 | 0.44 / 0.55; 0/0 | 0.66 / 0.76; 0/0 | 0.18 / 0.33; 0/0 | 0.28 / 0.46; 0/0 | 0.49 / 0.67; 2/0 |
| lasso | 0.27 / 0.44; 0/0 | 0.73 / 0.79; 0/0 | 0.78 / 0.82; 3/3 | 0.75 / 0.82; 1/1 | 0.80 / 0.86; 1/1 | 0.73 / 0.85; 1/1 |
| lasso_log | 0.58 / 0.62; 4/4 | 0.87 / 0.88; 11/11 | 0.89 / 0.91; 6/6 | 0.91 / 0.94; 12/12 | 0.46 / 0.45; 3/3 | 0.94 / 0.90; 9/9 |
| operon_old | 0.13 / 0.21; 0/0 | 0.11 / 0.18; 0/0 | 0.12 / 0.23; 0/0 | 0.13 / 0.32; 0/0 | 0.17 / 0.34; 0/0 | 0.18 / 0.36; 0/0 |
| pysr | 0.09 / 0.11; 0/0 | 0.12 / 0.30; 0/2 | 0.25 / 0.35; 1/0 | 0.07 / 0.15; 0/0 | 0.13 / 0.33; 1/1 | 0.09 / 0.39; 0/1 |
| sindy | 0.83 / 0.91; 0/0 | 0.97 / 1.00; 1/1 | 0.97 / 0.99; 5/5 | 0.83 / 0.84; 3/3 | 0.95 / 1.00; 3/3 | 0.80 / 0.91; 1/1 |
| sissopp | 0.09 / 0.40; 0/0 | 0.63 / 0.74; 10/10 | 0.68 / 0.77; 9/9 | 0.66 / 0.68; 11/11 | 0.50 / 0.62; 8/8 | 0.36 / 0.77; 5/5 |
| susier_Lp | 0.33 / 0.40; 0/0 | 0.06 / 0.06; 0/0 | 0.37 / 0.47; 0/0 | 0.12 / 0.30; 0/0 | 0.49 / 0.54; 0/0 | 0.50 / 0.67; 0/0 |
| susier_Lp_log | 0.52 / 0.50; 4/4 | 0.74 / 0.73; 11/11 | 0.66 / 0.69; 6/6 | 0.77 / 0.86; 12/12 | 0.20 / 0.21; 3/3 | 0.82 / 0.85; 9/9 |
| susier_pairs | 0.29 / 0.40; 0/0 | 0.15 / 0.21; 0/0 | 0.57 / 0.67; 4/4 | 0.45 / 0.63; 6/6 | 0.53 / 0.70; 4/4 | 0.63 / 0.75; 3/3 |
| susier_pairs_log | 0.49 / 0.52; 4/4 | 0.88 / 0.88; 13/13 | 0.76 / 0.76; 8/8 | 0.83 / 0.89; 13/13 | 0.43 / 0.43; 7/7 | 0.90 / 0.88; 11/11 |

**Same runs, in-range: v2 better / worse**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 |
| v2_120 | 2/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 1/0 of 17 | 0/0 of 17 |
| autofeat | 14/1 of 15 | 16/0 of 16 | 9/0 of 15 | 11/0 of 15 | 11/0 of 16 | 13/0 of 15 |
| bms | 11/4 of 17 | 11/3 of 17 | 7/8 of 17 | 4/5 of 17 | 4/13 of 17 | 11/3 of 17 |
| boom | 17/0 of 17 | 6/1 of 17 | 5/8 of 17 | 7/4 of 17 | 11/3 of 17 | 15/2 of 17 |
| boom_log | 16/0 of 17 | 17/0 of 17 | 10/4 of 17 | 13/2 of 17 | 6/8 of 17 | 15/2 of 17 |
| gplearn | 17/0 of 17 | 16/0 of 17 | 11/6 of 17 | 10/5 of 17 | 10/5 of 17 | 16/1 of 17 |
| lasso | 17/0 of 17 | 4/0 of 5 | 6/0 of 9 | 5/0 of 6 | 6/0 of 6 | 11/0 of 12 |
| lasso_log | 14/0 of 15 | 14/0 of 14 | 6/0 of 9 | 12/0 of 14 | 9/3 of 13 | 13/0 of 13 |
| operon_old | 13/2 of 17 | 6/1 of 17 | 7/7 of 17 | 9/4 of 17 | 10/5 of 17 | 11/2 of 17 |
| pysr | 13/0 of 17 | 11/3 of 17 | 8/8 of 17 | 8/6 of 17 | 4/10 of 17 | 11/3 of 17 |
| sindy | 2/1 of 3 | 6/0 of 6 | 2/0 of 6 | 6/2 of 8 | 2/1 of 5 | 5/0 of 6 |
| sissopp | 14/3 of 17 | 16/0 of 17 | 8/2 of 17 | 11/2 of 17 | 11/0 of 17 | 12/0 of 17 |
| susier_Lp | 17/0 of 17 | 3/2 of 17 | 5/8 of 17 | 7/6 of 17 | 11/3 of 17 | 15/2 of 17 |
| susier_Lp_log | 16/0 of 17 | 17/0 of 17 | 10/4 of 17 | 13/2 of 17 | 5/7 of 17 | 15/2 of 17 |
| susier_pairs | 17/0 of 17 | 6/1 of 17 | 9/4 of 17 | 11/3 of 17 | 11/3 of 17 | 15/0 of 17 |
| susier_pairs_log | 16/0 of 17 | 17/0 of 17 | 10/2 of 17 | 13/2 of 17 | 5/4 of 17 | 15/0 of 17 |

**Same runs, extrapolation: v2 better / worse**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 |
| v2_120 | 2/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 1/0 of 17 | 0/0 of 17 |
| autofeat | 14/1 of 15 | 16/0 of 16 | 8/1 of 15 | 11/0 of 15 | 9/2 of 16 | 13/0 of 15 |
| bms | 12/2 of 17 | 11/3 of 17 | 11/4 of 17 | 5/6 of 17 | 7/9 of 17 | 11/5 of 17 |
| boom | 16/1 of 17 | 7/5 of 17 | 8/6 of 17 | 8/3 of 17 | 11/6 of 17 | 13/3 of 17 |
| boom_log | 17/0 of 17 | 16/1 of 17 | 9/5 of 17 | 14/1 of 17 | 6/9 of 17 | 16/1 of 17 |
| gplearn | 17/0 of 17 | 16/1 of 17 | 14/3 of 17 | 12/5 of 17 | 10/7 of 17 | 14/3 of 17 |
| lasso | 16/1 of 17 | 4/1 of 5 | 6/1 of 9 | 6/0 of 6 | 6/0 of 6 | 9/0 of 12 |
| lasso_log | 14/1 of 15 | 13/1 of 14 | 5/1 of 9 | 12/0 of 14 | 6/6 of 13 | 13/0 of 13 |
| operon_old | 11/3 of 17 | 6/3 of 17 | 4/11 of 17 | 10/3 of 17 | 10/6 of 17 | 9/4 of 17 |
| pysr | 12/2 of 17 | 9/4 of 17 | 5/11 of 17 | 7/7 of 17 | 5/8 of 17 | 10/5 of 17 |
| sindy | 3/0 of 3 | 6/0 of 6 | 2/0 of 6 | 7/1 of 8 | 3/0 of 5 | 5/0 of 6 |
| sissopp | 16/1 of 17 | 14/1 of 17 | 8/3 of 17 | 10/2 of 17 | 10/2 of 17 | 13/1 of 17 |
| susier_Lp | 16/1 of 17 | 1/4 of 17 | 8/6 of 17 | 8/4 of 17 | 11/5 of 17 | 12/3 of 17 |
| susier_Lp_log | 17/0 of 17 | 15/1 of 17 | 9/5 of 17 | 14/1 of 17 | 6/8 of 17 | 16/1 of 17 |
| susier_pairs | 16/1 of 17 | 8/1 of 17 | 11/2 of 17 | 12/2 of 17 | 11/3 of 17 | 12/1 of 17 |
| susier_pairs_log | 17/0 of 17 | 16/1 of 17 | 9/3 of 17 | 13/1 of 17 | 5/5 of 17 | 15/0 of 17 |

Sources: fair_term autofeat: grid_autofeat_fair_term.jsonl 120 s; fair_term bms: grid_bms_fair_term.jsonl 120 s; fair_term boom: grid_boom_fair_term.jsonl 120 s; fair_term boom_log: grid_boom_fair_term.jsonl 120 s; fair_term gplearn: grid_gplearn_fair_term.jsonl 120 s; fair_term lasso: grid_lasso_fair_term.jsonl 120 s; fair_term lasso_log: grid_lasso_fair_term.jsonl 120 s; fair_term operon_old: grid_operon_fair_term_mdl1.jsonl 120 s; fair_term pysr: grid_pysr_fair_term_raw120.jsonl 120 s; fair_term sindy: grid_sindy_fair_term.jsonl 120 s; fair_term sissopp: grid_sissopp_fair_term.jsonl 120 s; fair_term susier_Lp: grid_susier_fair_term.jsonl 120 s; fair_term susier_Lp_log: grid_susier_fair_term.jsonl 120 s; fair_term susier_pairs: grid_susier_fair_term.jsonl 120 s; fair_term susier_pairs_log: grid_susier_fair_term.jsonl 120 s; fair_term v2: grid_v2_fair_term.jsonl 300 s; new_forms autofeat: grid_autofeat_new_forms.jsonl 120 s; new_forms bms: grid_bms_new_forms_raw120.jsonl 120 s; new_forms boom: grid_boom_new_forms.jsonl 120 s; new_forms boom_log: grid_boom_new_forms.jsonl 120 s; new_forms gplearn: grid_gplearn_new_forms.jsonl 120 s; new_forms lasso: grid_lasso_new_forms.jsonl 120 s; new_forms lasso_log: grid_lasso_new_forms.jsonl 120 s; new_forms operon_old: grid_operon_new_forms_mdl1.jsonl 120 s; new_forms pysr: grid_pysr_new_forms_raw120.jsonl 120 s; new_forms sindy: grid_sindy_new_forms.jsonl 120 s; new_forms sissopp: grid_sissopp_new_forms.jsonl 120 s; new_forms susier_Lp: grid_susier_new_forms.jsonl 120 s; new_forms susier_Lp_log: grid_susier_new_forms.jsonl 120 s; new_forms susier_pairs: grid_susier_new_forms.jsonl 120 s; new_forms susier_pairs_log: grid_susier_new_forms.jsonl 120 s; new_forms v2: grid_v2_new_forms.jsonl 300 s; random autofeat: grid_autofeat_random.jsonl 120 s; random bms: grid_bms_random.jsonl 120 s; random boom: grid_boom_random.jsonl 120 s; random boom_log: grid_boom_random.jsonl 120 s; random gplearn: grid_gplearn_random.jsonl 120 s; random lasso: grid_lasso_random.jsonl 120 s; random lasso_log: grid_lasso_random.jsonl 120 s; random operon_old: rand_base.jsonl 60 s; random pysr: grid_pysr_random_raw120.jsonl 120 s; random sindy: grid_sindy_random.jsonl 120 s; random sissopp: grid_sissopp_random.jsonl 120 s; random susier_Lp: grid_susier_random.jsonl 120 s; random susier_Lp_log: grid_susier_random.jsonl 120 s; random susier_pairs: grid_susier_random.jsonl 120 s; random susier_pairs_log: grid_susier_random.jsonl 120 s; random v2: grid_v2_random.jsonl 300 s; nguyen autofeat: grid_autofeat_nguyen.jsonl 120 s; nguyen bms: grid_bms_nguyen_raw120.jsonl 120 s; nguyen boom: grid_boom_nguyen.jsonl 120 s; nguyen boom_log: grid_boom_nguyen.jsonl 120 s; nguyen lasso: grid_lasso_nguyen.jsonl 120 s; nguyen lasso_log: grid_lasso_nguyen.jsonl 120 s; nguyen operon: grid_operon_nguyen.jsonl 120 s; nguyen operon_bic: grid_operon_nguyen.jsonl 120 s; nguyen operon_length: grid_operon_nguyen.jsonl 120 s; nguyen sindy: grid_sindy_nguyen.jsonl 120 s; nguyen sissopp: grid_sissopp_nguyen.jsonl 120 s; nguyen susier_Lp: grid_susier_nguyen.jsonl 120 s; nguyen susier_Lp_log: grid_susier_nguyen.jsonl 120 s; nguyen susier_pairs: grid_susier_nguyen.jsonl 120 s; nguyen susier_pairs_log: grid_susier_nguyen.jsonl 120 s; nguyen v2: grid_v2_nguyen.jsonl 300 s; poisson bms: grid_bms_poisson_raw120.jsonl 120 s; poisson boom: grid_boom_poisson.jsonl 120 s; poisson boom_log: grid_boom_poisson.jsonl 120 s; poisson glm_pairs: blgrid; poisson gplearn: grid_gplearn_poisson.jsonl 120 s; poisson lasso: grid_lasso_poisson.jsonl 120 s; poisson lasso_log: grid_lasso_poisson.jsonl 120 s; poisson pysr: grid_pysr_poisson.jsonl; poisson pysr_pois: blgrid; poisson pysr_poisson: grid_pysr_poisson.jsonl; poisson skl: blgrid; poisson susier_Lp: grid_susier_poisson.jsonl 120 s; poisson susier_Lp_log: grid_susier_poisson.jsonl 120 s; poisson susier_pairs: grid_susier_poisson.jsonl 120 s; poisson susier_pairs_log: grid_susier_poisson.jsonl 120 s; poisson v2: grid_v2_poisson.jsonl 300 s; linreg autofeat: grid_autofeat_linreg.jsonl 120 s; linreg bms: grid_bms_linreg.jsonl 120 s; linreg lasso: grid_lasso_linreg.jsonl 120 s; linreg pysr: grid_pysr_linreg_raw120.jsonl 120 s; linreg sindy: grid_sindy_linreg.jsonl 120 s; linreg sissopp: grid_sissopp_linreg.jsonl 120 s; linreg susier_pairs: grid_susier_linreg.jsonl 120 s; linreg v2: grid_v2_linreg.jsonl 300 s; classic autofeat: fm_classic.jsonl; classic bms: grid_bms_classic_raw120.jsonl 120 s; classic boom: grid_boom_classic.jsonl 120 s; classic boom_log: grid_boom_classic.jsonl 120 s; classic gplearn: classic_gplearn.jsonl; classic lasso: grid_lasso_classic.jsonl 120 s; classic lasso_log: grid_lasso_classic.jsonl 120 s; classic operon_old: fm_classic.jsonl; classic pysr: grid_pysr_classic.jsonl 120 s; classic pysr_old: bl_ref_classic.jsonl; classic sindy: classic_sindy.jsonl; classic sissopp: bl_ref_classic_sissopp.jsonl; classic susier_Lp: grid_susier_classic.jsonl 120 s; classic susier_Lp_log: grid_susier_classic.jsonl 120 s; classic susier_pairs: grid_susier_classic.jsonl 120 s; classic susier_pairs_log: grid_susier_classic.jsonl 120 s; classic v2: grid_v2_classic.jsonl 300 s; wide bms: blgrid; wide boom: grid_boom_wide.jsonl 120 s; wide boom_log: grid_boom_wide.jsonl 120 s; wide gplearn: blgrid; wide lasso: grid_lasso_wide.jsonl 120 s; wide lasso_log: grid_lasso_wide.jsonl 120 s; wide operon_old: blgrid; wide pysr: grid_pysr_wide.jsonl; wide pysr_old: blgrid; wide sissopp: blgrid; wide susier_Lp: grid_susier_wide.jsonl 120 s; wide susier_Lp_log: grid_susier_wide.jsonl 120 s; wide susier_pairs: grid_susier_wide.jsonl 120 s; wide susier_pairs_log: grid_susier_wide.jsonl 120 s; wide v2: grid_v2_wide.jsonl 300 s; autofe bms: blgrid; autofe boom: blgrid; autofe gplearn: blgrid; autofe lasso: blgrid; autofe operon: grid_operon_autofe.jsonl 120 s; autofe operon_bic: grid_operon_autofe.jsonl 120 s; autofe operon_length: grid_operon_autofe.jsonl 120 s; autofe operon_old: blgrid; autofe pysr: grid_pysr_autofe.jsonl; autofe pysr_old: blgrid; autofe sissopp: blgrid; autofe ss: blgrid; autofe susier_Lp: blgrid; autofe susier_pairs: blgrid; autofe v2: grid_v2_autofe.jsonl 300 s; odd bms: blgrid; odd boom: blgrid; odd gplearn: blgrid; odd lasso: blgrid; odd operon: grid_operon_odd.jsonl 120 s; odd operon_bic: grid_operon_odd.jsonl 120 s; odd operon_length: grid_operon_odd.jsonl 120 s; odd operon_old: grid_operon_odd_mdl1.jsonl 120 s; odd pysr: grid_pysr_odd.jsonl; odd pysr_old: blgrid; odd sissopp: blgrid; odd ss: blgrid; odd susier_Lp: blgrid; odd susier_pairs: blgrid; odd v2: grid_v2_odd.jsonl 300 s; srbench0 bms: srb_run 120 s 120.0 s; srbench0 boom: grid_boom_srbench0.jsonl 120 s; srbench0 boom_log: grid_boom_srbench0.jsonl 120 s; srbench0 gplearn: srb_run 120 s 120.0 s; srbench0 lasso: grid_lasso_srbench0.jsonl 120 s; srbench0 lasso_log: grid_lasso_srbench0.jsonl 120 s; srbench0 operon_old: srb_run 120 s 120.0 s; srbench0 pysr: srb_pysr600 600 s 600.0 s; srbench0 susier_Lp: grid_susier_srbench0.jsonl 120 s; srbench0 susier_Lp_log: grid_susier_srbench0.jsonl 120 s; srbench0 susier_pairs: grid_susier_srbench0.jsonl 120 s; srbench0 susier_pairs_log: grid_susier_srbench0.jsonl 120 s; srbench0 v2_fbadc8b: srb_run 120 s 120.0 s; srbench1 bms: srb_run 120 s 120.0 s; srbench1 boom: grid_boom_srbench1.jsonl 120 s; srbench1 boom_log: grid_boom_srbench1.jsonl 120 s; srbench1 gplearn: srb_run 120 s 120.0 s; srbench1 lasso: grid_lasso_srbench1.jsonl 120 s; srbench1 lasso_log: grid_lasso_srbench1.jsonl 120 s; srbench1 operon_old: srb_run 120 s 120.0 s; srbench1 pysr: srb_pysr600_n001 600 s 600.0 s; srbench1 susier_Lp: grid_susier_srbench1.jsonl 120 s; srbench1 susier_Lp_log: grid_susier_srbench1.jsonl 120 s; srbench1 susier_pairs: grid_susier_srbench1.jsonl 120 s; srbench1 susier_pairs_log: grid_susier_srbench1.jsonl 120 s; srbench1 v2_fbadc8b: srb_run 120 s 120.0 s; fair_term v2_120: grid_v2_fair_term.jsonl 300 s; new_forms v2_120: grid_v2_new_forms.jsonl 300 s; random v2_120: grid_v2_random.jsonl 300 s; nguyen v2_120: grid_v2_nguyen.jsonl 300 s; poisson v2_120: grid_v2_poisson.jsonl 300 s; linreg v2_120: grid_v2_linreg.jsonl 300 s; classic v2_120: grid_v2_classic.jsonl 300 s; wide v2_120: grid_v2_wide.jsonl 300 s; autofe v2_120: grid_v2_autofe.jsonl 300 s; odd v2_120: grid_v2_odd.jsonl 300 s
