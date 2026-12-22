
### suites

**Exact recovery**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 47/120 | 163/210 | 42/102 | 19/36 | 18/48 | 51/60 | 209/240 | 96/108 | 18/21 | 15/16 |
| autofeat | 5/120 | 5/210 |  |  |  |  | 24/240 |  |  |  |
| bms | 44/120 | 68/106 | 15/40 | 29/36 | 5/48 | 0/20 | 36/56 | 84/108 | 9/21 | 11/16 |
| boom | 0/120 |  | 12/102 |  |  |  | 0/240 |  | 3/21 | 0/16 |
| boom_log | 0/120 |  | 12/102 |  |  |  | 57/240 |  |  |  |
| glm_pairs |  |  |  |  | 0/48 |  |  |  |  |  |
| gplearn | 0/120 | 29/210 | 1/102 |  | 0/48 |  | 31/240 | 50/108 | 0/21 | 4/16 |
| lasso | 3/120 |  | 0/102 |  |  |  | 5/240 |  | 0/21 | 0/16 |
| lasso_log | 0/120 |  | 2/102 |  |  |  | 30/240 |  |  |  |
| operon (provisional) | 14/120 |  | 28/102 |  |  |  | 97/240 | 56/108 | 3/21 | 14/16 |
| pysr | 57/120 | 47/70 | 33/102 |  |  |  | 143/240 | 84/108 | 10/21 | 11/16 |
| pysr_pois |  |  |  |  | 0/48 |  |  |  |  |  |
| sindy | 3/120 | 13/210 |  |  |  |  | 46/240 |  |  |  |
| sissopp | 16/120 | 37/210 |  |  |  |  | 73/240 | 25/108 | 1/21 | 2/16 |
| skl |  |  |  |  | 0/48 |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 3/21 | 0/16 |
| susier_Lp | 0/120 |  | 17/102 |  |  |  | 0/240 |  | 3/21 | 0/16 |
| susier_Lp_log | 0/120 |  | 13/102 |  |  |  | 57/240 |  |  |  |
| susier_pairs | 3/120 |  | 10/102 |  |  |  | 6/240 |  | 2/21 | 0/16 |
| susier_pairs_log | 0/120 |  | 11/102 |  |  |  | 34/240 |  |  |  |

**In-range: median (% of runs < .01 / % > 1)**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0.008 (57/0) | 0.004 (77/0) | 0.055 (21/0) | 0.012 (47/0) | 0.142 (0/0) | 0.015 (33/0) cut 4 | 0.004 (78/0) | 0.002 (88/0) | 0.004 (100/0) | 0.006 (69/0) |
| autofeat | 0.038 to 0.073 (10/0) cut 17 | 0.053 to 0.091 (10/0) cut 28 |  |  |  |  | 0.067 to 0.122 (12/0) cut 40 |  |  |  |
| bms | 0.013 (44/0) | 0.004 (70/0) n=106 | 0.073 (12/0) n=40 | 0.004 (78/0) | 0.238 (0/0) | 1.000 (0/0) n=20 | 0.004 (70/0) n=56 | 2e-4 (87/0) | 0.012 (43/0) | 0.001 (62/0) |
| boom | 0.212 (0/6) |  | 0.246 (4/1) |  |  |  | 0.384 (0/7) |  | 0.171 (14/0) | 0.294 (0/0) |
| boom_log | 0.153 (2/5) |  | 0.801 (6/1) |  |  |  | 0.320 (12/4) |  |  |  |
| glm_pairs |  |  |  |  | 0.191 to 0.486 (0/0) cut 12 |  |  |  |  |  |
| gplearn | 0.148 (2/6) | 0.132 (6/0) | 0.243 (0/11) |  | 0.347 (0/2) |  | 0.114 (10/0) | 0.017 to 0.034 (46/0) cut 3 | 0.176 (0/0) cut 1 | 0.249 (25/0) |
| lasso | 0.159 (2/4) |  | 0.044 to 1.000 (0/0) cut 47 |  |  |  | 0.301 (2/6) |  | 0.010 to 0.090 (19/0) cut 6 | 0 to 1.000 (0/0) cut 16 |
| lasso_log | 0.135 (2/6) |  | 0.609 to 1.000 (2/1) cut 24 |  |  |  | 0.274 (12/4) |  |  |  |
| operon (provisional) | 0.047 (14/5) |  | 0.089 (7/0) |  |  |  | 0.050 (35/0) | 0.004 (56/0) | 0.032 (10/0) | 0.006 (56/0) |
| pysr | 0.011 (48/0) | 0.004 (69/0) n=70 | 0.067 (22/0) |  |  |  | 0.003 (66/0) | 3e-4 (83/0) | 0.022 (43/0) | 0 (69/0) |
| pysr_pois |  |  |  |  | 0.469 (0/0) |  |  |  |  |  |
| sindy | 0 to 1.000 (17/0) cut 67 | 6e-4 to 0.764 (17/0) cut 103 |  |  |  |  | 0.026 (24/1) |  |  |  |
| sissopp | 0.014 (39/0) | 0.021 (34/0) |  |  |  |  | 0.018 (38/0) | 0.004 (69/0) | 0.006 (71/0) | 0.016 (31/0) |
| skl |  |  |  |  | 0.244 to 0.438 (0/0) cut 12 |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 0.171 (14/0) | 0.294 (0/0) |
| susier_Lp | 0.212 (0/6) |  | 0.255 (5/0) |  |  |  | 0.384 (0/6) |  | 0.171 (14/0) | 0.294 (0/0) |
| susier_Lp_log | 0.154 (2/6) |  | 0.760 (6/1) |  |  |  | 0.319 (12/4) |  |  |  |
| susier_pairs | 0.159 (2/6) |  | 0.307 (4/0) |  |  |  | 0.308 (2/6) |  | 0.088 (29/0) | 0.139 (12/0) |
| susier_pairs_log | 0.135 (2/6) |  | 1.000 (5/3) |  |  |  | 0.280 (12/4) |  |  |  |

**Extrapolation: median (% < .01 / % > 1)**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0.010 (50/2) | 0.002 (76/1) | 0.054 (18/2) | 0.096 (28/8) | 0.275 (0/23) | 0.018 to 0.026 (30/0) cut 4 | 0.004 (72/0) | 0.001 (86/0) | 0.003 (71/0) | 0.004 (69/0) |
| autofeat | 0.120 to 0.308 (7/18) cut 17 | 0.588 to 1.000 (8/41) cut 28 |  |  |  |  | 0.297 to 0.699 (8/28) cut 40 |  |  |  |
| bms | 0.020 (38/6) | 0.003 (66/10) n=106 | 0.109 (15/8) n=40 | 0.135 (44/19) | 0.561 (0/23) | 1.000 (0/0) n=20 | 0.006 (61/0) n=56 | 2e-4 (81/1) | 0.047 (33/0) | 0.001 (62/6) |
| boom | 0.229 (2/5) |  | 0.289 (2/19) |  |  |  | 0.608 (0/42) |  | 0.176 (14/14) | 0.269 (0/12) |
| boom_log | 0.218 (3/10) |  | 1.000 (6/8) |  |  |  | 0.665 (8/18) |  |  |  |
| glm_pairs |  |  |  |  | 0.326 to 1.000 (0/29) cut 12 |  |  |  |  |  |
| gplearn | 0.202 (0/14) | 0.270 (4/14) | 0.455 (1/30) |  | 0.774 (0/21) |  | 0.254 (10/20) | 0.025 to 0.042 (46/4) cut 3 | 0.356 (0/10) cut 1 | 0.155 (25/0) |
| lasso | 0.233 (2/8) |  | 0.066 to 1.000 (0/14) cut 47 |  |  |  | 0.822 (2/45) |  | 0.025 to 0.204 (14/5) cut 6 | 0 to 1.000 (0/0) cut 16 |
| lasso_log | 0.298 (1/9) |  | 0.709 to 1.000 (3/3) cut 24 |  |  |  | 0.777 (10/18) |  |  |  |
| operon (provisional) | 0.067 (22/3) |  | 0.099 (10/14) |  |  |  | 0.046 (36/22) | 0.004 (53/12) | 0.136 (10/0) | 0.003 (69/0) |
| pysr | 0.011 (48/2) | 0.004 (66/4) n=70 | 0.087 (18/9) |  |  |  | 0.005 (58/2) | 3e-4 (83/0) | 0.014 (38/0) | 0 (62/0) |
| pysr_pois |  |  |  |  | 0.717 (0/33) |  |  |  |  |  |
| sindy | 0 to 1.000 (5/13) cut 67 | 6e-4 to 1.000 (7/25) cut 103 |  |  |  |  | 1.247 (5/55) |  |  |  |
| sissopp | 0.045 (28/10) | 0.072 (25/27) |  |  |  |  | 0.059 (28/16) | 0.018 (39/13) | 0.009 (52/0) | 0.018 (38/0) |
| skl |  |  |  |  | 0.260 to 0.962 (0/25) cut 12 |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 0.175 (14/14) | 0.269 (0/12) |
| susier_Lp | 0.238 (2/5) |  | 0.298 (6/19) |  |  |  | 0.560 (0/40) |  | 0.176 (14/14) | 0.270 (0/12) |
| susier_Lp_log | 0.219 (4/11) |  | 1.000 (6/8) |  |  |  | 0.669 (8/18) |  |  |  |
| susier_pairs | 0.203 (2/5) |  | 0.531 (4/18) |  |  |  | 0.764 (2/42) |  | 0.178 (29/29) | 0.242 (12/12) |
| susier_pairs_log | 0.297 (0/10) |  | 1.000 (4/8) |  |  |  | 0.768 (8/19) |  |  |  |

**Capped mean, in-range / extrapolation; failed runs**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0.02 / 0.08; 0/0 | 0.01 / 0.04; 0/1 | 0.22 / 0.28; 18/18 | 0.02 / 0.27; 0/0 | 0.23 / 0.42; 0/0 | 0.12 / 0.14; 0/0 | 0.01 / 0.02; 1/0 | 0.01 / 0.02; 0/0 | 0.00 / 0.01; 0/0 | 0.01 / 0.01; 0/0 |
| autofeat | 0.27 / 0.49; 0/0 | 0.34 / 0.66; 0/0 |  |  |  |  | 0.31 / 0.61; 0/0 |  |  |  |
| bms | 0.04 / 0.12; 0/0 | 0.07 / 0.16; 2/1 | 0.17 / 0.22; 0/0 | 0.01 / 0.32; 0/0 | 0.31 / 0.54; 0/2 | 1.00 / 1.00; 20/20 | 0.03 / 0.10; 0/1 | 0.01 / 0.02; 0/0 | 0.07 / 0.13; 1/1 | 0.07 / 0.10; 0/0 |
| boom | 0.32 / 0.32; 0/0 |  | 0.31 / 0.40; 0/0 |  |  |  | 0.42 / 0.61; 0/0 |  | 0.23 / 0.37; 0/0 | 0.32 / 0.38; 0/0 |
| boom_log | 0.30 / 0.35; 3/3 |  | 0.62 / 0.64; 45/45 |  |  |  | 0.47 / 0.55; 65/65 |  |  |  |
| glm_pairs |  |  |  |  | 0.51 / 0.69; 0/0 |  |  |  |  |  |
| gplearn | 0.24 / 0.37; 0/0 | 0.17 / 0.38; 4/2 | 0.40 / 0.55; 2/0 |  | 0.39 / 0.70; 0/1 |  | 0.16 / 0.41; 0/0 | 0.14 / 0.20; 0/0 | 0.20 / 0.47; 0/0 | 0.22 / 0.24; 0/0 |
| lasso | 0.27 / 0.32; 0/0 |  | 0.68 / 0.76; 6/6 |  |  |  | 0.34 / 0.63; 0/0 |  | 0.35 / 0.50; 0/0 | 1.00 / 1.00; 0/0 |
| lasso_log | 0.27 / 0.38; 3/3 |  | 0.77 / 0.79; 45/45 |  |  |  | 0.46 / 0.62; 65/65 |  |  |  |
| operon (provisional) | 0.20 / 0.23; 0/0 |  | 0.14 / 0.27; 0/0 |  |  |  | 0.20 / 0.31; 0/0 | 0.17 / 0.23; 0/0 | 0.04 / 0.12; 0/0 | 0.01 / 0.02; 0/0 |
| pysr | 0.04 / 0.11; 0/1 | 0.03 / 0.07; 1/0 | 0.13 / 0.25; 3/2 |  |  |  | 0.02 / 0.10; 0/1 | 0.01 / 0.01; 0/0 | 0.02 / 0.07; 0/0 | 0.03 / 0.01; 0/0 |
| pysr_pois |  |  |  |  | 0.46 / 0.74; 0/0 |  |  |  |  |  |
| sindy | 0.59 / 0.76; 0/0 | 0.53 / 0.79; 0/0 |  |  |  |  | 0.07 / 0.68; 0/0 |  |  |  |
| sissopp | 0.05 / 0.18; 0/0 | 0.16 / 0.38; 6/6 |  |  |  |  | 0.05 / 0.26; 0/0 | 0.02 / 0.19; 0/0 | 0.01 / 0.03; 0/0 | 0.02 / 0.04; 0/0 |
| skl |  |  |  |  | 0.51 / 0.68; 0/0 |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 0.22 / 0.37; 0/0 | 0.32 / 0.39; 0/0 |
| susier_Lp | 0.32 / 0.32; 0/0 |  | 0.31 / 0.41; 0/0 |  |  |  | 0.42 / 0.60; 0/0 |  | 0.23 / 0.37; 0/0 | 0.32 / 0.39; 0/0 |
| susier_Lp_log | 0.30 / 0.35; 3/3 |  | 0.62 / 0.64; 45/45 |  |  |  | 0.47 / 0.55; 65/65 |  |  |  |
| susier_pairs | 0.28 / 0.31; 0/0 |  | 0.44 / 0.56; 17/17 |  |  |  | 0.36 / 0.64; 0/0 |  | 0.18 / 0.45; 0/0 | 0.17 / 0.33; 0/0 |
| susier_pairs_log | 0.27 / 0.39; 3/3 |  | 0.71 / 0.73; 56/56 |  |  |  | 0.46 / 0.62; 65/65 |  |  |  |

**Same runs, in-range: v2 better / worse**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0/0 of 120 | 0/0 of 210 | 0/0 of 102 | 0/0 of 36 | 0/0 of 48 | 0/0 of 56 | 0/0 of 240 | 0/0 of 108 | 0/0 of 21 | 0/0 of 16 |
| autofeat | 92/2 of 103 | 165/1 of 182 |  |  |  |  | 177/2 of 200 |  |  |  |
| bms | 52/39 of 120 | 26/25 of 106 | 26/8 of 40 | 6/27 of 36 | 28/9 of 48 | 16/0 of 16 | 16/21 of 56 | 18/40 of 108 | 15/1 of 21 | 5/7 of 16 |
| boom | 120/0 of 120 |  | 61/18 of 102 |  |  |  | 239/1 of 240 |  | 18/0 of 21 | 16/0 of 16 |
| boom_log | 120/0 of 120 |  | 77/16 of 102 |  |  |  | 229/5 of 240 |  |  |  |
| glm_pairs |  |  |  |  | 30/3 of 36 |  |  |  |  |  |
| gplearn | 120/0 of 120 | 201/2 of 210 | 80/17 of 102 |  | 40/5 of 48 |  | 217/17 of 240 | 55/31 of 105 | 20/0 of 20 | 12/3 of 16 |
| lasso | 117/1 of 120 |  | 49/0 of 55 |  |  |  | 233/2 of 240 |  | 15/0 of 15 | 0/0 of 0 |
| lasso_log | 120/0 of 120 |  | 68/3 of 78 |  |  |  | 232/4 of 240 |  |  |  |
| operon (provisional) | 103/4 of 120 |  | 56/21 of 102 |  |  |  | 151/23 of 240 | 58/7 of 108 | 19/0 of 21 | 5/0 of 16 |
| pysr | 56/44 of 120 | 23/24 of 70 | 55/30 of 102 |  |  |  | 86/73 of 240 | 21/36 of 108 | 15/2 of 21 | 5/9 of 16 |
| pysr_pois |  |  |  |  | 41/6 of 48 |  |  |  |  |  |
| sindy | 24/19 of 53 | 83/6 of 107 |  |  |  |  | 216/6 of 240 |  |  |  |
| sissopp | 69/30 of 120 | 152/12 of 210 |  |  |  |  | 176/14 of 240 | 58/10 of 108 | 13/3 of 21 | 16/0 of 16 |
| skl |  |  |  |  | 26/6 of 36 |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 18/0 of 21 | 16/0 of 16 |
| susier_Lp | 120/0 of 120 |  | 58/21 of 102 |  |  |  | 239/1 of 240 |  | 18/0 of 21 | 16/0 of 16 |
| susier_Lp_log | 120/0 of 120 |  | 76/15 of 102 |  |  |  | 227/5 of 240 |  |  |  |
| susier_pairs | 117/0 of 120 |  | 69/11 of 102 |  |  |  | 233/1 of 240 |  | 15/0 of 21 | 12/0 of 16 |
| susier_pairs_log | 120/0 of 120 |  | 76/8 of 102 |  |  |  | 224/5 of 240 |  |  |  |

**Same runs, extrapolation: v2 better / worse**

| method | fair_term | new_forms | random | nguyen | poisson | linreg | classic | wide | autofe | odd |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 0/0 of 120 | 0/0 of 210 | 0/0 of 102 | 0/0 of 36 | 0/0 of 48 | 0/0 of 56 | 0/0 of 240 | 0/0 of 108 | 0/0 of 21 | 0/0 of 16 |
| autofeat | 88/7 of 103 | 162/11 of 182 |  |  |  |  | 178/4 of 200 |  |  |  |
| bms | 53/43 of 120 | 31/25 of 106 | 27/7 of 40 | 13/21 of 36 | 28/16 of 48 | 15/0 of 16 | 22/15 of 56 | 22/40 of 108 | 17/3 of 21 | 5/8 of 16 |
| boom | 113/6 of 120 |  | 63/24 of 102 |  |  |  | 239/1 of 240 |  | 18/0 of 21 | 16/0 of 16 |
| boom_log | 110/8 of 120 |  | 78/17 of 102 |  |  |  | 232/4 of 240 |  |  |  |
| glm_pairs |  |  |  |  | 30/5 of 36 |  |  |  |  |  |
| gplearn | 106/13 of 120 | 193/11 of 210 | 83/19 of 102 |  | 35/11 of 48 |  | 211/17 of 240 | 55/26 of 105 | 20/0 of 20 | 12/3 of 16 |
| lasso | 108/7 of 120 |  | 47/3 of 55 |  |  |  | 234/2 of 240 |  | 14/0 of 15 | 0/0 of 0 |
| lasso_log | 111/6 of 120 |  | 63/9 of 78 |  |  |  | 232/2 of 240 |  |  |  |
| operon (provisional) | 92/14 of 120 |  | 50/30 of 102 |  |  |  | 148/29 of 240 | 55/10 of 108 | 19/0 of 21 | 4/2 of 16 |
| pysr | 54/44 of 120 | 24/23 of 70 | 45/39 of 102 |  |  |  | 90/75 of 240 | 18/40 of 108 | 15/4 of 21 | 5/9 of 16 |
| pysr_pois |  |  |  |  | 35/9 of 48 |  |  |  |  |  |
| sindy | 43/6 of 53 | 93/3 of 107 |  |  |  |  | 226/3 of 240 |  |  |  |
| sissopp | 67/35 of 120 | 156/15 of 210 |  |  |  |  | 175/21 of 240 | 69/9 of 108 | 10/7 of 21 | 10/2 of 16 |
| skl |  |  |  |  | 22/9 of 36 |  |  |  |  |  |
| ss |  |  |  |  |  |  |  |  | 18/0 of 21 | 16/0 of 16 |
| susier_Lp | 113/6 of 120 |  | 56/23 of 102 |  |  |  | 239/1 of 240 |  | 18/0 of 21 | 16/0 of 16 |
| susier_Lp_log | 109/8 of 120 |  | 77/16 of 102 |  |  |  | 229/7 of 240 |  |  |  |
| susier_pairs | 110/6 of 120 |  | 70/10 of 102 |  |  |  | 233/0 of 240 |  | 17/1 of 21 | 14/1 of 16 |
| susier_pairs_log | 113/6 of 120 |  | 75/10 of 102 |  |  |  | 232/6 of 240 |  |  |  |

### random, by family (17 each)

**Exact recovery**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 8/17 | 15/17 | 0/17 | 1/17 | 9/17 | 9/17 |
| bms | 5/17 | 10/17 | 0/6 |  |  |  |
| boom | 0/17 | 12/17 | 0/17 | 0/17 | 0/17 | 0/17 |
| boom_log | 1/17 | 0/17 | 0/17 | 0/17 | 11/17 | 0/17 |
| gplearn | 0/17 | 0/17 | 0/17 | 0/17 | 1/17 | 0/17 |
| lasso | 0/17 | 0/17 | 0/17 | 0/17 | 0/17 | 0/17 |
| lasso_log | 0/17 | 0/17 | 0/17 | 0/17 | 2/17 | 0/17 |
| operon (provisional) | 4/17 | 10/17 | 4/17 | 0/17 | 5/17 | 5/17 |
| pysr | 7/17 | 9/17 | 1/17 | 0/17 | 12/17 | 4/17 |
| susier_Lp | 0/17 | 16/17 | 0/17 | 0/17 | 1/17 | 0/17 |
| susier_Lp_log | 1/17 | 0/17 | 0/17 | 0/17 | 12/17 | 0/17 |
| susier_pairs | 0/17 | 9/17 | 0/17 | 0/17 | 1/17 | 0/17 |
| susier_pairs_log | 1/17 | 0/17 | 0/17 | 0/17 | 10/17 | 0/17 |

**In-range: median (% of runs < .01 / % > 1)**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0.021 (24/0) | 0.055 (24/0) | 0.238 (6/0) | 0.046 (29/0) | 0.039 (29/0) | 0.038 (12/0) |
| bms | 0.052 (24/0) | 0.060 (6/0) | 0.300 (0/0) n=6 |  |  |  |
| boom | 0.290 (0/0) | 0.055 (18/0) | 0.282 (0/0) | 0.069 (6/0) | 0.379 (0/6) | 0.520 (0/0) |
| boom_log | 0.358 (0/6) | 1.000 (0/0) | 0.751 (0/0) | 1.000 (0/0) | 0.025 (35/0) | 1.000 (0/0) |
| gplearn | 0.193 (0/18) | 0.376 (0/12) | 0.742 (0/18) | 0.134 (0/6) | 0.164 (0/6) | 0.427 (0/6) |
| lasso | 0.241 (0/0) | 0 to 1.000 (0/0) cut 12 | 0.034 to 1.000 (0/0) cut 8 | 0 to 1.000 (0/0) cut 11 | 0 to 1.000 (0/0) cut 11 | 0.514 to 0.815 (0/0) cut 5 |
| lasso_log | 0.288 to 0.477 (0/6) cut 2 | 1.000 (0/0) cut 3 | 0.146 to 1.000 (0/0) cut 8 | 1.000 (0/0) cut 3 | 0.026 to 0.221 (12/0) cut 4 | 1.000 (0/0) cut 4 |
| operon (provisional) | 0.084 (12/0) | 0.075 (6/0) | 0.103 (6/0) | 0.133 (0/0) | 0.062 (12/0) | 0.075 (6/0) |
| pysr | 0.072 (24/0) | 0.098 (18/0) | 0.188 (12/0) | 0.039 (29/0) | 0.017 (41/0) | 0.066 (6/0) |
| susier_Lp | 0.294 (0/0) | 0.044 (24/0) | 0.284 (0/0) | 0.069 (6/0) | 0.379 (0/0) | 0.519 (0/0) |
| susier_Lp_log | 0.358 (0/6) | 1.000 (0/0) | 0.741 (0/0) | 1.000 (0/0) | 0.023 (35/0) | 1.000 (0/0) |
| susier_pairs | 0.266 (0/0) | 0.076 (24/0) | 0.564 (0/0) | 0.226 (0/0) | 0.339 (0/0) | 0.581 (0/0) |
| susier_pairs_log | 0.327 (0/6) | 1.000 (0/6) | 1.000 (0/6) | 1.000 (0/0) | 0.090 (29/0) | 1.000 (0/0) |

**Extrapolation: median (% < .01 / % > 1)**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0.018 (35/0) | 0.071 (24/6) | 0.393 (0/0) | 0.032 (6/0) | 0.069 (29/6) | 0.075 (12/0) |
| bms | 0.051 (24/12) | 0.092 (12/6) | 0.275 (0/0) n=6 |  |  |  |
| boom | 0.291 (0/24) | 0.035 (12/0) | 0.226 (0/24) | 0.193 (0/12) | 0.491 (0/18) | 0.586 (0/35) |
| boom_log | 0.407 (0/6) | 1.000 (0/0) | 1.000 (0/18) | 1.000 (0/12) | 0.020 (35/0) | 1.000 (0/12) |
| gplearn | 0.358 (0/24) | 0.401 (0/24) | 1.532 (0/53) | 0.231 (6/12) | 0.391 (0/24) | 0.774 (0/47) |
| lasso | 0.254 (0/24) | 0 to 1.000 (0/6) cut 12 | 0.047 to 1.000 (0/12) cut 8 | 0 to 1.000 (0/6) cut 11 | 0 to 1.000 (0/6) cut 11 | 0.606 to 1.000 (0/29) cut 5 |
| lasso_log | 0.407 to 0.657 (0/6) cut 2 | 1.000 (0/0) cut 3 | 0.032 to 1.000 (0/6) cut 8 | 1.000 (0/6) cut 3 | 0.040 to 0.125 (18/0) cut 4 | 1.000 (0/0) cut 4 |
| operon (provisional) | 0.101 (6/6) | 0.092 (18/6) | 0.108 (0/12) | 0.101 (0/24) | 0.078 (24/18) | 0.132 (12/18) |
| pysr | 0.062 (24/0) | 0.092 (18/12) | 0.158 (12/12) | 0.045 (6/0) | 0.017 (41/18) | 0.245 (6/12) |
| susier_Lp | 0.277 (0/24) | 0.036 (29/0) | 0.290 (0/24) | 0.193 (6/12) | 0.493 (0/18) | 0.593 (0/35) |
| susier_Lp_log | 0.406 (0/6) | 1.000 (0/0) | 1.000 (0/18) | 1.000 (0/12) | 0.019 (35/0) | 1.000 (0/12) |
| susier_pairs | 0.240 (0/24) | 0.095 (24/12) | 0.646 (0/18) | 0.701 (0/12) | 0.796 (0/18) | 0.849 (0/24) |
| susier_pairs_log | 0.406 (0/6) | 1.000 (0/6) | 1.000 (0/18) | 1.000 (0/12) | 0.033 (24/0) | 1.000 (0/6) |

**Capped mean, in-range / extrapolation; failed runs**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0.04 / 0.04; 0/0 | 0.07 / 0.12; 0/0 | 0.48 / 0.52; 7/7 | 0.26 / 0.28; 4/4 | 0.34 / 0.41; 5/5 | 0.16 / 0.30; 2/2 |
| bms | 0.12 / 0.22; 0/0 | 0.18 / 0.18; 0/0 | 0.27 / 0.37; 0/0 |  |  |  |
| boom | 0.33 / 0.39; 0/0 | 0.07 / 0.06; 0/0 | 0.35 / 0.42; 0/0 | 0.12 / 0.30; 0/0 | 0.49 / 0.54; 0/0 | 0.50 / 0.67; 0/0 |
| boom_log | 0.52 / 0.51; 4/4 | 0.75 / 0.73; 11/11 | 0.67 / 0.69; 6/6 | 0.78 / 0.86; 12/12 | 0.20 / 0.21; 3/3 | 0.82 / 0.85; 9/9 |
| gplearn | 0.33 / 0.53; 0/0 | 0.44 / 0.55; 0/0 | 0.66 / 0.76; 0/0 | 0.18 / 0.33; 0/0 | 0.28 / 0.46; 0/0 | 0.49 / 0.67; 2/0 |
| lasso | 0.27 / 0.44; 0/0 | 0.73 / 0.79; 0/0 | 0.78 / 0.82; 3/3 | 0.75 / 0.82; 1/1 | 0.80 / 0.86; 1/1 | 0.73 / 0.85; 1/1 |
| lasso_log | 0.58 / 0.62; 4/4 | 0.87 / 0.88; 11/11 | 0.89 / 0.91; 6/6 | 0.91 / 0.94; 12/12 | 0.46 / 0.45; 3/3 | 0.94 / 0.90; 9/9 |
| operon (provisional) | 0.13 / 0.21; 0/0 | 0.11 / 0.18; 0/0 | 0.12 / 0.23; 0/0 | 0.13 / 0.32; 0/0 | 0.17 / 0.34; 0/0 | 0.18 / 0.36; 0/0 |
| pysr | 0.09 / 0.12; 0/0 | 0.11 / 0.30; 0/1 | 0.25 / 0.33; 1/0 | 0.06 / 0.12; 0/0 | 0.17 / 0.26; 2/1 | 0.08 / 0.33; 0/0 |
| susier_Lp | 0.33 / 0.40; 0/0 | 0.06 / 0.06; 0/0 | 0.37 / 0.47; 0/0 | 0.12 / 0.30; 0/0 | 0.49 / 0.54; 0/0 | 0.50 / 0.67; 0/0 |
| susier_Lp_log | 0.52 / 0.50; 4/4 | 0.74 / 0.73; 11/11 | 0.66 / 0.69; 6/6 | 0.77 / 0.86; 12/12 | 0.20 / 0.21; 3/3 | 0.82 / 0.85; 9/9 |
| susier_pairs | 0.29 / 0.40; 0/0 | 0.15 / 0.21; 0/0 | 0.57 / 0.67; 4/4 | 0.45 / 0.63; 6/6 | 0.53 / 0.70; 4/4 | 0.63 / 0.75; 3/3 |
| susier_pairs_log | 0.49 / 0.52; 4/4 | 0.88 / 0.88; 13/13 | 0.76 / 0.76; 8/8 | 0.83 / 0.89; 13/13 | 0.43 / 0.43; 7/7 | 0.90 / 0.88; 11/11 |

**Same runs, in-range: v2 better / worse**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 |
| bms | 11/4 of 17 | 11/3 of 17 | 4/1 of 6 |  |  |  |
| boom | 17/0 of 17 | 6/1 of 17 | 5/8 of 17 | 7/4 of 17 | 11/3 of 17 | 15/2 of 17 |
| boom_log | 16/0 of 17 | 17/0 of 17 | 10/4 of 17 | 13/2 of 17 | 6/8 of 17 | 15/2 of 17 |
| gplearn | 17/0 of 17 | 16/0 of 17 | 11/6 of 17 | 10/5 of 17 | 10/5 of 17 | 16/1 of 17 |
| lasso | 17/0 of 17 | 4/0 of 5 | 6/0 of 9 | 5/0 of 6 | 6/0 of 6 | 11/0 of 12 |
| lasso_log | 14/0 of 15 | 14/0 of 14 | 6/0 of 9 | 12/0 of 14 | 9/3 of 13 | 13/0 of 13 |
| operon (provisional) | 13/2 of 17 | 6/1 of 17 | 7/7 of 17 | 9/4 of 17 | 10/5 of 17 | 11/2 of 17 |
| pysr | 13/0 of 17 | 11/3 of 17 | 8/8 of 17 | 7/6 of 17 | 5/10 of 17 | 11/3 of 17 |
| susier_Lp | 17/0 of 17 | 3/2 of 17 | 5/8 of 17 | 7/6 of 17 | 11/3 of 17 | 15/2 of 17 |
| susier_Lp_log | 16/0 of 17 | 17/0 of 17 | 10/4 of 17 | 13/2 of 17 | 5/7 of 17 | 15/2 of 17 |
| susier_pairs | 17/0 of 17 | 6/1 of 17 | 9/4 of 17 | 11/3 of 17 | 11/3 of 17 | 15/0 of 17 |
| susier_pairs_log | 16/0 of 17 | 17/0 of 17 | 10/2 of 17 | 13/2 of 17 | 5/4 of 17 | 15/0 of 17 |

**Same runs, extrapolation: v2 better / worse**

| method | law | sparse_lin | lin_odd | rational | mult_log | periodic |
|---|---|---|---|---|---|---|
| v2 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 | 0/0 of 17 |
| bms | 13/2 of 17 | 11/3 of 17 | 3/2 of 6 |  |  |  |
| boom | 16/1 of 17 | 7/5 of 17 | 8/6 of 17 | 8/3 of 17 | 11/6 of 17 | 13/3 of 17 |
| boom_log | 17/0 of 17 | 16/1 of 17 | 9/5 of 17 | 14/1 of 17 | 6/9 of 17 | 16/1 of 17 |
| gplearn | 17/0 of 17 | 16/1 of 17 | 14/3 of 17 | 12/5 of 17 | 10/7 of 17 | 14/3 of 17 |
| lasso | 16/1 of 17 | 4/1 of 5 | 6/1 of 9 | 6/0 of 6 | 6/0 of 6 | 9/0 of 12 |
| lasso_log | 14/1 of 15 | 13/1 of 14 | 5/1 of 9 | 12/0 of 14 | 6/6 of 13 | 13/0 of 13 |
| operon (provisional) | 11/3 of 17 | 6/3 of 17 | 4/11 of 17 | 10/3 of 17 | 10/6 of 17 | 9/4 of 17 |
| pysr | 12/2 of 17 | 9/4 of 17 | 5/11 of 17 | 5/7 of 17 | 5/9 of 17 | 9/6 of 17 |
| susier_Lp | 16/1 of 17 | 1/4 of 17 | 8/6 of 17 | 8/4 of 17 | 11/5 of 17 | 12/3 of 17 |
| susier_Lp_log | 17/0 of 17 | 15/1 of 17 | 9/5 of 17 | 14/1 of 17 | 6/8 of 17 | 16/1 of 17 |
| susier_pairs | 16/1 of 17 | 8/1 of 17 | 11/2 of 17 | 12/2 of 17 | 11/3 of 17 | 12/1 of 17 |
| susier_pairs_log | 17/0 of 17 | 16/1 of 17 | 9/3 of 17 | 13/1 of 17 | 5/5 of 17 | 15/0 of 17 |

Sources: fair_term autofeat: grid_autofeat_fair_term.jsonl 120 s; fair_term bms: grid_bms_fair_term.jsonl 120 s; fair_term boom: grid_boom_fair_term.jsonl 120 s; fair_term boom_log: grid_boom_fair_term.jsonl 120 s; fair_term gplearn: grid_gplearn_fair_term.jsonl 120 s; fair_term lasso: grid_lasso_fair_term.jsonl 120 s; fair_term lasso_log: grid_lasso_fair_term.jsonl 120 s; fair_term operon: grid_operon_fair_term.jsonl 120 s; fair_term pysr: grid_pysr_fair_term.jsonl 120 s; fair_term sindy: grid_sindy_fair_term.jsonl 120 s; fair_term sissopp: grid_sissopp_fair_term.jsonl 120 s; fair_term susier_Lp: grid_susier_fair_term.jsonl 120 s; fair_term susier_Lp_log: grid_susier_fair_term.jsonl 120 s; fair_term susier_pairs: grid_susier_fair_term.jsonl 120 s; fair_term susier_pairs_log: grid_susier_fair_term.jsonl 120 s; fair_term v2: grid_v2_fair_term.jsonl 300 s; new_forms autofeat: grid_autofeat_new_forms.jsonl 120 s; new_forms bms: grid_bms_new_forms.jsonl 120 s; new_forms gplearn: grid_gplearn_new_forms.jsonl 120 s; new_forms pysr: rand_base.jsonl 60 s; new_forms sindy: grid_sindy_new_forms.jsonl 120 s; new_forms sissopp: grid_sissopp_new_forms.jsonl 120 s; new_forms v2: grid_v2_new_forms.jsonl 300 s; random bms: rand_base.jsonl 60 s; random boom: grid_boom_random.jsonl 120 s; random boom_log: grid_boom_random.jsonl 120 s; random gplearn: grid_gplearn_random.jsonl 120 s; random lasso: grid_lasso_random.jsonl 120 s; random lasso_log: grid_lasso_random.jsonl 120 s; random operon: rand_base.jsonl 60 s; random pysr: rand_base.jsonl 60 s; random susier_Lp: grid_susier_random.jsonl 120 s; random susier_Lp_log: grid_susier_random.jsonl 120 s; random susier_pairs: grid_susier_random.jsonl 120 s; random susier_pairs_log: grid_susier_random.jsonl 120 s; random v2: grid_v2_random.jsonl 300 s; nguyen bms: grid_bms_nguyen.jsonl 120 s; nguyen v2: grid_v2_nguyen.jsonl 300 s; poisson bms: grid_bms_poisson.jsonl 120 s; poisson glm_pairs: blgrid; poisson gplearn: grid_gplearn_poisson.jsonl 120 s; poisson pysr_pois: blgrid; poisson skl: blgrid; poisson v2: v2_poisson.jsonl; linreg bms: grid_bms_linreg.jsonl 120 s; linreg v2: v2_linreg.jsonl; classic autofeat: fm_classic.jsonl; classic bms: fm_bms; classic boom: grid_boom_classic.jsonl 120 s; classic boom_log: grid_boom_classic.jsonl 120 s; classic gplearn: classic_gplearn.jsonl; classic lasso: grid_lasso_classic.jsonl 120 s; classic lasso_log: grid_lasso_classic.jsonl 120 s; classic operon: fm_classic.jsonl; classic pysr: bl_ref_classic.jsonl; classic sindy: classic_sindy.jsonl; classic sissopp: bl_ref_classic_sissopp.jsonl; classic susier_Lp: grid_susier_classic.jsonl 120 s; classic susier_Lp_log: grid_susier_classic.jsonl 120 s; classic susier_pairs: grid_susier_classic.jsonl 120 s; classic susier_pairs_log: grid_susier_classic.jsonl 120 s; classic v2: v2_classic.jsonl; wide bms: blgrid; wide gplearn: blgrid; wide operon: blgrid; wide pysr: blgrid; wide sissopp: blgrid; wide v2: grid_v2_wide.jsonl 300 s; autofe bms: blgrid; autofe boom: blgrid; autofe gplearn: blgrid; autofe lasso: blgrid; autofe operon: blgrid; autofe pysr: blgrid; autofe sissopp: blgrid; autofe ss: blgrid; autofe susier_Lp: blgrid; autofe susier_pairs: blgrid; autofe v2: v2_autofe.jsonl; odd bms: blgrid; odd boom: blgrid; odd gplearn: blgrid; odd lasso: blgrid; odd operon: blgrid; odd pysr: blgrid; odd sissopp: blgrid; odd ss: blgrid; odd susier_Lp: blgrid; odd susier_pairs: blgrid; odd v2: grid_v2_odd.jsonl 300 s
