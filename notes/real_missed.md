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
