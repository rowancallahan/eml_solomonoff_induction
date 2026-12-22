Right by the auditor (grid-audit, strict) / rows graded, standard budget; empty = not graded at this budget. Rows with a non-empty `use` are left out, so some denominators are below the suite size (v2 on SRBench: crashed standard runs were rerun at 600 s and are not counted here). The runners' own verdict is `exact_runner` in all_runs.csv and is not comparable between packages.

| method | classic | wide | autofe | linreg | odd | poisson | nguyen | new_forms | fair_term | random | srbench_clean | srbench_noise1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 209/240 | 96/108 | 18/21 | 51/60 | 15/16 | 19/48 | 10/36 | 162/210 | 47/120 | 42/102 | 19/25 | 21/32 |
| final1 | 212/240 | 101/107 | 18/21 | 51/60 | 16/16 | 24/48 | 13/36 | 171/210 | 68/120 | 60/102 | 36/54 | 36/54 |
| pysr | 175/240 | 75/108 | 13/21 | 15/60 | 9/16 | 0/48 | 22/36 | 140/210 | 58/120 | 25/102 | 37/54 | 30/54 |
| operon | 186/240 | 56/108 | 13/21 | 18/60 | 16/16 | 17/48 | 11/36 | 165/210 | 54/120 | 25/102 | 40/54 | 40/54 |
| bms | 167/240 | 85/108 | 10/21 | 0/60 | 11/16 | 10/48 | 12/36 | 140/210 | 45/120 | 32/102 | 23/54 | 21/54 |
| sissopp | 81/240 | 53/108 | 13/21 | 14/60 | 6/16 | 2/48 | 6/36 | 88/210 | 12/120 | 18/102 |  |  |
| gplearn | 24/240 | 50/108 | 0/21 | 0/47 | 4/16 | 0/48 | 7/29 | 23/209 | 0/120 | 2/102 | 7/54 | 6/52 |
| sindy | 14/238 | 14/108 | 0/21 | 4/60 | 0/16 | 0/42 | 0/36 | 13/209 | 3/120 | 0/102 |  |  |
| autofeat | 22/199 | 21/108 | 0/21 | 2/60 | 0/16 | 3/48 | 0/36 | 5/210 | 5/119 | 0/60 |  |  |
| boom | 0/240 | 0/108 | 3/21 | 29/60 | 0/16 | 0/48 | 0/36 | 0/210 | 0/120 |  | 0/54 | 0/54 |
| susier_Lp | 0/240 | 0/108 | 3/21 | 24/58 | 0/16 | 5/48 | 0/36 | 0/210 | 0/120 |  | 1/54 | 1/54 |
| lasso | 5/240 | 6/108 | 0/21 | 0/60 | 0/16 | 1/48 | 0/36 | 8/210 | 3/120 |  | 3/54 | 3/54 |
