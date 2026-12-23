Right by the auditor (grid-audit, strict), standard budget. A crash, timeout or out-of-memory counts as wrong. `n of N run`: the other jobs never ran. `not graded`: ran, no grade for this run (left out of the fraction). The runners' own verdict is `exact_runner` in all_runs.csv and is not comparable between packages.

| method | classic | wide | autofe | linreg | odd | poisson | nguyen | new_forms | fair_term | random | srbench_clean | srbench_noise1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 209/240 | 96/108 | 18/21 | 51/60 | 15/16 | 19/48 | 10/36 | 162/210 | 47/120 | 42/102 | 19/54 | 21/54 |
| final1 | 212/240 | 101/108 | 18/21 | 53/60 | 16/16 | 24/48 | 13/36 | 171/210 | 68/120 | 60/102 | 36/54 | 36/54 |
| pysr | 175/240 | 75/108 | 13/21 | 15/60 | 9/16 | 0/48 | 22/36 | 140/210 | 58/120 | 25/102 | 37/54 | 30/54 |
| operon | 186/240 | 56/108 | 13/21 | 18/60 | 16/16 | 17/48 | 11/36 | 165/210 | 54/120 | 25/102 | 40/54 | 40/54 |
| bms | 167/240 | 85/108 | 10/21 | 0/60 | 11/16 | 10/48 | 12/36 | 140/210 | 45/120 | 32/102 | 25/54 | 22/54 |
| sissopp | 81/240 | 53/108 | 13/21 | 14/60 | 6/16 | 2/48 | 6/36 | 88/210 | 12/120 | 18/102 |  |  |
| gplearn | 24/240 | 50/108 | 0/21 | 0/47 (13 not graded) | 4/16 | 0/48 | 7/29 (7 not graded) | 23/209 (1 not graded) | 0/120 | 2/102 | 7/54 | 6/54 |
| sindy | 14/238 (2 not graded) | 14/108 | 0/21 | 4/60 | 0/16 | 0/48 | 0/36 | 13/209 (1 not graded) | 3/120 | 0/102 |  |  |
| autofeat | 22/239 (1 not graded) | 21/108 | 0/21 | 2/60 | 0/16 | 3/48 | 0/36 | 5/210 | 5/119 (1 not graded) | 2/102 |  |  |
| boom | 0/240 | 0/108 | 3/21 | 29/60 | 0/16 | 0/48 | 0/36 | 0/210 | 0/120 | - (102 not graded) | 0/54 | 0/54 |
| susier_Lp | 0/240 | 0/108 | 3/21 | 24/60 | 0/16 | 5/48 | 0/36 | 0/210 | 0/120 | - (102 not graded) | 1/54 | 1/54 |
| lasso | 5/240 | 6/108 | 0/21 | 0/60 | 0/16 | 1/48 | 0/36 | 8/210 | 3/120 | 0/6 (96 not graded) | 3/54 | 3/54 |

newlaw360 (360 random laws with an added linear term, graded once; a separate test, not pooled):

| method | right |
|---|---|
| bms | 58/360 |
| final_a331ec8 | 221/360 |
| operon | 220/360 |
| operon_default | 116/360 |
| pysr | 246/360 |
| pysr_pick | 266/360 |
| sissopp | 33/360 |
