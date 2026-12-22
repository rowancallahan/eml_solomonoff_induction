Operon, 120 s grid, rows with p >= 50 and N <= 200. Right = exact under each suite's own rule (linreg: the true inputs and nothing else). From stored fronts, no new runs (report_operon_pick.py).

| suite | rows | p >= 50, N <= 200 | right: default | right: BIC | right: fair | default only | fair only | sd estimate / true sd: median (range) | ratio < 0.8 | source commit |
|---|---|---|---|---|---|---|---|---|---|---|
| wide | 108 | 0 | - | - | - | - | - | - | - | ddb16c1 |
| linreg | 60 | 20 | 5 | 0 | 0 | 5 | 0 | 0.409 (0.307 to 2.26) | 16 | ddb16c1 |
| random | 102 | 28 | 6 | 2 | 9 | 3 | 6 | 0.704 (0.157 to 1.23) | 20 | 2adb586 |
| fair_term | 120 | 0 | - | - | - | - | - | - | - | 2adb586 |
