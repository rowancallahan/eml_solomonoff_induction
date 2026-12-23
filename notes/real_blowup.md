# Predictions that leave the scale of y

Five folds, 28 development sets; `real_blowup.py` (definitions there).

| method | folds | held-out rows | outside the training box | not finite | > 3 R beyond y | > 1 R beyond y | of these outside the box | folds touched |
|---|---|---|---|---|---|---|---|---|
| ours | 140 | 32411 | 182 | 2 | 2 | 3 | 2 | 3 |
| operon_length | 140 | 32411 | 182 | 1 | 5 | 6 | 2 | 5 |
| operon_bic | 140 | 32411 | 191 | 1 | 6 | 11 | 3 | 9 |
| operon_mdl | 140 | 32411 | 167 | 1 | 4 | 5 | 1 | 4 |
| pysr | 140 | 32411 | 112 | 0 | 0 | 0 | 0 | 0 |
| pysr_pick | 140 | 32411 | 154 | 0 | 0 | 0 | 0 | 0 |

| method | set, fold | beyond y, in R | distance from the box, in range / N | error of the fold | equation |
|---|---|---|---|---|---|
| operon_bic | ctr23_abalone f0 | inf | 10.7 | inf | `((-0.03581869602203369) + (1.00426363945007324 * (log((594.74017333984375000 * X4)) + (((-` |
| operon_bic | ctr23_forest_fires f0 | 107 | inside | 2.29e+05 | `(6.49371004104614258 + (0.98904228210449219 * ((((exp(((((5.50541543960571289 * X1) + (-51` |
| operon_bic | ctr23_forest_fires f2 | 37.9 | inside | 1.97e+04 | `(5.91500473022460938 + (0.99251675605773926 * (((((((sin((2.92581987380981445 * X6)) - ((-` |
| operon_bic | pmlb_574_house_16H f2 | 22.3 | 1193.5 | 101 | `(1622.08471679687500000 + (0.97736126184463501 * (((((((((-141.37528991699218750) * X4) - ` |
| operon_bic | ctr23_abalone f1 | 9.34 | inside | 28 | `((-0.03195396810770035) + (1.00298130512237549 * ((exp((((-19.65631675720214844) * X6) - (` |
| operon_bic | ctr23_forest_fires f1 | 5.55 | inside | 1.51 | `(2.15201115608215332 + (1.03139626979827881 * (exp(sin((1.32244491577148438 * X6))) * (exp` |
| operon_bic | ctr23_forest_fires f1 | 1.99 | inside | 1.51 | `(2.15201115608215332 + (1.03139626979827881 * (exp(sin((1.32244491577148438 * X6))) * (exp` |
| operon_bic | ctr23_abalone f1 | 1.36 | inside | 28 | `((-0.03195396810770035) + (1.00298130512237549 * ((exp((((-19.65631675720214844) * X6) - (` |
| operon_bic | ctr23_QSAR_fish_toxicity f3 | 1.12 | 124.3 | 0.986 | `(0.02411677688360214 + (0.99437123537063599 * (((3.61410284042358398 + (((-0.1380793154239` |
| operon_bic | uci_auto_mpg f0 | 1.07 | inside | 1.4 | `(0.00519345793873072 + (0.99980109930038452 * (((((0.00495170522481203 * X4) + ((-0.041696` |
| operon_bic | ctr23_california_housing f0 | 1.03 | inside | 0.416 | `(8212.94433593750000000 + (0.96836775541305542 * ((((((0.01266667339950800 * X3) + ((((-1.` |
| operon_length | pmlb_1027_ESL f2 | inf | 48.8 | inf | `((-0.04740416631102562) + (0.99223572015762329 * (((0.19881729781627655 * X4) * (log((1.52` |
| operon_length | ctr23_forest_fires f0 | 107 | inside | 2.29e+05 | `(6.49371004104614258 + (0.98904228210449219 * ((((exp(((((5.50541543960571289 * X1) + (-51` |
| operon_length | ctr23_forest_fires f2 | 37.9 | inside | 1.97e+04 | `(5.91500473022460938 + (0.99251675605773926 * (((((((sin((2.92581987380981445 * X6)) - ((-` |
| operon_length | pmlb_574_house_16H f2 | 31 | 1193.5 | 193 | `(1421.49035644531250000 + (0.98003488779067993 * (log((0.08109595626592636 * X1)) * ((((((` |
| operon_length | ctr23_forest_fires f1 | 5.73 | inside | 1.56 | `(4.92585945129394531 + (0.94949370622634888 * (exp(((0.00250162743031979 * X11) / sin((0.0` |
| operon_length | ctr23_forest_fires f1 | 2 | inside | 1.56 | `(4.92585945129394531 + (0.94949370622634888 * (exp(((0.00250162743031979 * X11) / sin((0.0` |
| operon_mdl | pmlb_1027_ESL f2 | inf | 48.8 | inf | `((-0.04740416631102562) + (0.99223572015762329 * (((0.19881729781627655 * X4) * (log((1.52` |
| operon_mdl | ctr23_forest_fires f0 | 107 | inside | 2.29e+05 | `(6.49371004104614258 + (0.98904228210449219 * ((((exp(((((5.50541543960571289 * X1) + (-51` |
| operon_mdl | ctr23_forest_fires f2 | 37.9 | inside | 1.97e+04 | `(5.91500473022460938 + (0.99251675605773926 * (((((((sin((2.92581987380981445 * X6)) - ((-` |
| operon_mdl | ctr23_forest_fires f1 | 5.73 | inside | 1.56 | `(4.92585945129394531 + (0.94949370622634888 * (exp(((0.00250162743031979 * X11) / sin((0.0` |
| operon_mdl | ctr23_forest_fires f1 | 2 | inside | 1.56 | `(4.92585945129394531 + (0.94949370622634888 * (exp(((0.00250162743031979 * X11) / sin((0.0` |
| ours | pmlb_1027_ESL f2 | inf | 48.8 | inf | `mul(mul(ln(mul(x1, x2)), ln(x3)), x4)` |
| ours | ctr23_abalone f0 | inf | 10.7 | inf | `ln(x4) + mul(div(x5, x6), sqrt(x8)) + x7` |
| ours | ctr23_california_housing f4 | 1.29 | inside | 0.401 | `exp(mul(cube(x1), c*add(add(add(add(add(inv(x2), c*sqrt(x8)), c*x3), c*sin(x2)), c*cos(c*x` |
