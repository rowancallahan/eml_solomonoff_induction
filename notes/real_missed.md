# What the equations miss on six measured sets (real_missed.py, results/real_missed.json)

Corrections fitted to the training residuals of the stored fits, scored on the held-out rows; share of the gap to TabPFN recovered.

| set | ours | TabPFN | curves | pairs | smooth | stumps | trees | rows repaired | terms | time used | sweeps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pmlb_574_house_16H | 0.564 | 0.367 | 0.533 (15%) | 0.491 (37%) | 0.484 (41%) | 0.542 (11%) | 0.495 (35%) | 0 | 3.0 | 1.01, 1.06, 1.06, 1.03, 1.01 | 10+0, 31+0, 40+0, 40+0, 10+0 |
| ctr23_physiochemical_protein | 0.674 | 0.508 | 0.667 (4%) | 0.644 (18%) | 0.566 (65%) | 0.666 (5%) | 0.604 (42%) | 0 | 5.0 | 1.00, 1.00, 1.00, 1.00, 1.00 | 40+31, 11+1, 12+25, 37+3, 11+14 |
| pmlb_547_no2 | 0.500 | 0.371 | 0.434 (52%) | 0.421 (61%) | 0.411 (69%) | 0.454 (36%) | 0.399 (79%) | 0 | 5.0 | 1.01, 1.00, 1.00, 1.00, 1.00 | 10+0, 40+40, 40+13, 10+0, 13+0 |
| ctr23_california_housing | 0.312 | 0.185 | 0.294 (14%) | 0.278 (27%) | 0.270 (33%) | 0.292 (16%) | 0.260 (41%) | 0 | 4.2 | 1.01, 1.00, 1.01, 1.01, 1.05 | 40+0, 40+0, 40+0, 40+0, 40+0 |
| ctr23_abalone | 0.448 | 0.428 | 0.445 (17%) | 0.444 (20%) | 0.440 (38%) | 0.444 (19%) | 0.451 (-14%) | 1 | 2.4 | 1.00, 1.00, 1.00, 1.00, 1.00 | 40+28, 40+40, 40+40, 40+0, 40+11 |
| ctr23_airfoil_self_noise | 0.129 | 0.023 | 0.123 (6%) | 0.076 (50%) | 0.035 (89%) | 0.128 (1%) | 0.060 (65%) | 0 | 8.4 | 1.02, 1.03, 1.02, 1.03, 1.02 | 40+0, 40+0, 40+0, 40+0, 40+0 |
| mean | 0.438 | 0.314 | 0.416 (18%) | 0.392 (37%) | 0.368 (56%) | 0.421 (14%) | 0.378 (48%) | | | | |

- Interactions are the main part: curves of single inputs 18%, with pairs 37%, smooth of any order 56%; only on no2 are curves the larger part.
- Steps are not the reason: single-input steps 14%, trees 48%, both below their smooth counterparts.
- abalone: one row with an infinite prediction, replaced by the training mean here, makes .096 of the .116 loss.
- 44% stays unrecovered; the corrections see only our residuals, so this does not show that it is unreachable.
- All 30 fits ran to the time limit; no size limit exists. In 19 of 30 the winning noise model did no sweep of the full chains. Search and price cannot be separated from stored fits; the test would be 4 times the time on the same sets.
- The six sets were chosen because we lose on them, so the shares do not describe real data in general.

## Time or price? (written before any fit)

The same 30 folds with 1 and 4 times the budget, both on one host (`TIMES=1|4`, real_time.py), because the stored fits come from hosts of different speed. Rows without a finite prediction get the training mean in both.

- Time matters on a set if the error falls by at least max(.01, 10% of the gap to TabPFN) from x 1 to x 4; time matters overall if that holds on at least 3 of the 6 sets.
- Score up by 3 nats or more (median of the folds) but error not down by that amount: a question of prior or noise, not of search.
- Neither score nor error moves: the search has found what the prior likes; what is missing is priced out.
- What the time buys: number of terms, and of terms with 2 or more inputs, with x 1 and x 4.
- No verdict on real data in general: six sets, chosen because we lose on them. One seed.

Change of plan, written before any row of the time test was read here: the host's measured speed factor moved from 1.26 (x 1) to 1.98 (x 4), so the raw budgets differ by 6.3, not 4. The x 4 run goes on; x 1 is repeated after it with the factor held at that of x 4 (x1b), raw ratio exactly 4. The reading above applies to x1b against x 4. The first x 1 run is reported beside it. The number of scored graphs (n_scored) in each pair shows how much more search was really done.

### Result (90 fits by runner-3, none failed; x1b against x 4, one host, same factor)

| set | x 1 | x 4 | TabPFN | gain | needed | score gain, nats | terms | terms with 2+ inputs | same equation | graphs scored, x 4 / x 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| pmlb_574_house_16H | 0.516 | 0.640 | 0.367 | -0.124 | 0.015 | +21.7 (+0.0..+77.3) | 3.0 -> 4.2 | 1.2 -> 1.2 | 1 of 5 | 5.4 (1.9..7.3) |
| ctr23_physiochemical_protein | 0.674 | 0.674 | 0.508 | +0.000 | 0.017 | +0.0 (-0.0..+0.1) | 5.0 -> 5.0 | 1.2 -> 1.2 | 5 of 5 | 1.0 (1.0..1.0) |
| pmlb_547_no2 | 0.500 | 0.500 | 0.371 | +0.000 | 0.013 | +0.0 (+0.0..+0.0) | 5.0 -> 5.0 | 0.6 -> 0.6 | 5 of 5 | 1.0 (1.0..1.0) |
| ctr23_california_housing | 0.315 | 0.305 | 0.185 | +0.010 | 0.013 | +10.1 (+0.1..+29.9) | 4.6 -> 6.2 | 2.2 -> 2.6 | 1 of 5 | 1.8 (1.0..4.4) |
| ctr23_abalone | 0.448 | 0.447 | 0.428 | +0.001 | 0.010 | +0.0 (-0.0..+7.0) | 2.4 -> 2.4 | 1.2 -> 1.2 | 4 of 5 | 1.0 (1.0..1.2) |
| ctr23_airfoil_self_noise | 0.131 | 0.267 | 0.023 | -0.136 | 0.011 | -470.9 (-513.0..+35.7) | 8.8 -> 7.2 | 4.0 -> 3.6 | 0 of 5 | 1.0 (0.9..1.1) |

mean gain -0.042; at or above the amount needed on 0 of 6

| set | fold | score x 4 - x 1, nats | error x 1 | error x 4 | change | seconds x 1, x 4 |
|---|---|---|---|---|---|---|
| pmlb_574_house_16H | 0 | +42.7 | 0.573 | 0.473 | -0.100 | 223, 876 |
| pmlb_574_house_16H | 1 | +1.7 | 0.522 | 0.534 | +0.012 | 225, 879 |
| pmlb_574_house_16H | 2 | +21.7 | 0.422 | 0.514 | +0.092 | 224, 876 |
| pmlb_574_house_16H | 3 | +77.3 | 0.546 | 1.267 | +0.721 | 220, 877 |
| pmlb_574_house_16H | 4 | +0.0 | 0.572 | 0.572 | +0.000 | 220, 522 |
| ctr23_physiochemical_protein | 0 | +0.0 | 0.683 | 0.683 | +0.000 | 219, 262 |
| ctr23_physiochemical_protein | 1 | +0.1 | 0.654 | 0.654 | +0.000 | 220, 308 |
| ctr23_physiochemical_protein | 2 | +0.0 | 0.650 | 0.650 | +0.000 | 211, 257 |
| ctr23_physiochemical_protein | 3 | -0.0 | 0.674 | 0.674 | +0.000 | 219, 382 |
| ctr23_physiochemical_protein | 4 | +0.0 | 0.712 | 0.712 | +0.000 | 219, 251 |
| pmlb_547_no2 | 0 | +0.0 | 0.595 | 0.595 | +0.000 | 221, 320 |
| pmlb_547_no2 | 1 | +0.0 | 0.432 | 0.432 | +0.000 | 219, 394 |
| pmlb_547_no2 | 2 | +0.0 | 0.525 | 0.525 | +0.000 | 219, 500 |
| pmlb_547_no2 | 3 | +0.0 | 0.437 | 0.437 | +0.000 | 219, 373 |
| pmlb_547_no2 | 4 | +0.0 | 0.526 | 0.526 | +0.000 | 219, 276 |
| ctr23_california_housing | 0 | +2.1 | 0.274 | 0.271 | -0.003 | 221, 876 |
| ctr23_california_housing | 1 | +23.5 | 0.285 | 0.281 | -0.004 | 219, 876 |
| ctr23_california_housing | 2 | +10.1 | 0.315 | 0.297 | -0.019 | 222, 890 |
| ctr23_california_housing | 3 | +29.9 | 0.310 | 0.287 | -0.023 | 220, 876 |
| ctr23_california_housing | 4 | +0.1 | 0.397 | 0.397 | +0.000 | 223, 885 |
| ctr23_abalone | 0 | +0.4 | 0.495 | 0.495 | +0.000 | 220, 325 |
| ctr23_abalone | 1 | -0.0 | 0.463 | 0.463 | +0.000 | 219, 250 |
| ctr23_abalone | 2 | -0.0 | 0.468 | 0.468 | +0.000 | 219, 398 |
| ctr23_abalone | 3 | +7.0 | 0.425 | 0.421 | -0.004 | 219, 440 |
| ctr23_abalone | 4 | +0.0 | 0.390 | 0.390 | +0.000 | 219, 320 |
| ctr23_airfoil_self_noise | 0 | -513.0 | 0.116 | 0.347 | +0.231 | 223, 886 |
| ctr23_airfoil_self_noise | 1 | -16.0 | 0.117 | 0.125 | +0.008 | 224, 881 |
| ctr23_airfoil_self_noise | 2 | +35.7 | 0.109 | 0.101 | -0.009 | 222, 883 |
| ctr23_airfoil_self_noise | 3 | -470.9 | 0.181 | 0.388 | +0.207 | 223, 880 |
| ctr23_airfoil_self_noise | 4 | -476.9 | 0.139 | 0.387 | +0.249 | 225, 893 |

folds with a score higher by more than 3 nats: 8; error lower in 6, median change -0.006

- **By the fixed reading: time does not help the package as it is.** 0 of 6 sets reach the needed gain. The first x 1 run gives the same verdict.
- **airfoil is not a verdict about time but of the fall to the first stage when no kept state is proven finite** (below). Without it, five sets: 0 of 5 reach the amount; closest is california, +.010 of .013 needed.
- protein, no2 and abalone stop by themselves after 250 to 500 s. protein and no2 give the same equations: there time is not the limit at all.
- house_16H and california still gain score: 8 folds of the 30 rise by more than 3 nats, and the error falls in 6 of them (median -.006). california falls in all three such folds (-.004 to -.023). house_16H falls once (-.100) and rises twice (+.092, +.721); in fold 3 one held-out row (predicted 700,000, true 183,000, inside the training box) makes most of the rise, without it .56 -> .82. By the reading, house_16H is a question of prior or noise.

### Good equations not proven finite (finite_loss.py; not changed, reported)

**Corrected after a finding of search-additive: random points do not show that an equation is finite; the box is now searched at its corners and edges first, then by descent.**

The answer may only be an equation proven finite on the box of the training inputs. The proof is interval arithmetic with a limit of 2,000 cells. Only the 30 best states of the peeling are kept and tested; if none passes, the answer falls back to the first stage.
- airfoil fold 0, normal noise: best state -2,917.8 nats, 30 of 30 not proven; the answer is the first-stage equation, -3,475.8. Fold 3: -2,862.8 against -3,487.9. The lognormal side can hide this when it wins, so it also happens at x 1 (normal noise, folds 0 and 4).
- **Fold 4: the proof was RIGHT to reject.** In the best three states the denominator changes sign in the box (smallest value -2.4, -.9, -2.7), so there is a true pole; 65,536 inner points and all 32 corners show no failure.
- **Folds 0 and 3: not proven, open.** No zero found on the corners, the edges (2,001 points each) or by descent from the lowest points: smallest denominator 67 (fold 0), smallest argument of the logarithm .10 (fold 3; .089 in another run). This is no proof that they are finite. 50,000 cells of the interval proof do not decide them.
- In fold 0 the peeling had scored 1,644 states; one that passes the proof has -3,007.4, 468 nats better than the answer, but it is number 141. In fold 3 none of the first 564 passes.
- Fold 1 (x 4, normal noise) shows the same fall in the stored rows and was not reproduced; its reason is open.
- How often in the 245 stored real fits: the complete fall is visible in at most 2 (kin8nm, folds 0 and 3, not checked). Not visible in the rows, so not counted: partial losses, and losses in the noise model that did not win.
- Two possible repairs, neither made: keep the 30 best states that PASS the proof, not the 30 best; or a sharper proof (monotone parts, common inputs), which could decide folds 0 and 3 either way. Neither would bring back the best states of fold 4, rightly.
