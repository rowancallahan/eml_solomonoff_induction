# Faster regression move: profile and plan (no code changed; combined candidate, infer.py cab4aa5ecc41b9ca)

## Where the time goes (budget 110 s, one thread; results/diag/peel_profile.txt, peel_lines.txt)
| operation | airfoil f0 (N 1,200, p 5; stopped by the deadline) | family 810090 (N 280, p 9; 12.8 s) | family 810063 (N 441, p 818; stopped by the deadline) |
|---|---|---|---|
| `solve`: best subset of 200 - 600 columns | 42%, 5,833 calls of 8.3 ms | 27%, 1,547 of 2.2 ms | 47%, 6,878 of 7.6 ms |
| `Model.fit`: constants of a whole equation | 31%, 1,376 of 26 ms | 3%, 366 of 1.2 ms | 10%, 2,509 of 4.3 ms |
| `waves`: scan for sines | 13%, 10 of 1.5 s | **62%**, 4 of 2.0 s | 4%, 10 of .46 s |
| `guess`: predicted score | 7% | 0% | 1% |
| `table`: next factor | 2% | 3% | 8% |
| library and pool of the chains, chains | 1% | 1.5% | 25% |

- Inside `solve`: building the weighted column matrix with its norms takes about a quarter to a third (2.7 / .5 / 2.1 ms). Then 23 - 30 "best further column" steps per call, mostly swaps, .02 - .05 ms each, and one matrix product per new column (.02 - .16 ms).
- Inside `Model.fit` (airfoil): Jacobians 48%, scipy's own work 36%, residuals 15%. A few fits run into the limit of calls (16 of 976 on airfoil, 61 of 907 on 810063) and take 16% and 54% of the fitting time.

## A fault found on the way: columns of different size (diag/gram_scale.py)
`solve` inverts the Gram matrix of the chosen columns unscaled, with a cut-off at 1e-15. If column sizes differ by more than about 3e7 (raw units: x1^3 up to 8e12 next to x5 = .01), well determined directions are cut off and the step picks a column that is truly worse. a331ec8 has it too. It touches proposals only, never the score of an equation.

| data | regressions with a truly worse pick (> 1 nat) | largest loss, nats |
|---|---|---|
| airfoil f0: combined / a331ec8 | 23% / 22% | 667 / 692 |
| california housing f0 | 12% | 2,724 |
| concrete f0 | 10% | 600 |
| auto-mpg f0 | 5% | 411 |
| kin8nm, 2 family sets, 1 of 4 laws | 0 | |
| 3 of 4 laws | .1 - .6% | 68 |

With scaled columns (one line) the claimed cost is right except in a handful of cases. **But the answers do not get better:** 4 real sets x 5 folds, 1x, paired: mean error .1720 -> .1738, score higher in 6 fits, lower in 5 (airfoil .1075 -> .1039, california .2964 -> .3063, concrete .1410 -> .1407, auto-mpg .1430 -> .1443). Exact scoring repairs most wrong picks. So: a matter of correctness, not a gain.

It matters for the plan: what is cut off depends on rounding. A faster `solve` can give equal answers on raw-unit data only after the scaling, and the scaling itself changes some answers.

## Plan
Factor of the part: measured on real inputs of the three cases (diag/peel_micro.py) unless marked "guess". Factor of the whole fit: computed from the shares above, not measured.

| rank | change | factor of the part | whole fit: airfoil / 810090 / 810063 | lines | equal answers? | easy to check? |
|---|---|---|---|---|---|---|
| 1 | scan: sum and difference of two frequencies from the same four real products | product 2.1 / 1.8 / 1.8 | 1.05 / 1.3 / 1.02 | +3 | yes up to rounding; the scan only ranks, exact fits follow | yes |
| 2 | `solve` without the weighted matrix: norms and products straight from the constant columns; needs the scaling | building 2.3 / 2.3 / 2.5 | 1.08 / 1.04 / 1.09 | +4, +1 scaling | only against a version with scaling | yes |
| 3 | all swaps of a set in one step from one inverse | swaps 2.8 / 1.5 / 2.3 | 1.04 / 1.02 / 1.05 (guess) | +6 | as 2; 395 of 395 choices equal on the two family sets, 265 of 295 on airfoil (the fault above) | fairly |
| 4 | scan in float32 on top of 1 | product 3.8 / 3.1 / 3.1 in total | +.02 / +.2 / 0 | +1 | ranks may swap in near ties | yes |
| 5 | derivatives of the constants in one pass instead of one evaluation per constant | Jacobian about 2 (guess) | 1.08 / 1.01 / 1.02 | +20 | nearly; the fit takes slightly other steps | less |
| 6 | compiled inner loop for `solve` | 3 - 4 (guess) | 1.4 / 1.25 / 1.5 | +60 and a compiler | as 2 | no |

- **Recommended: 1 alone.** Three lines, no new idea, and the only one that clearly helps ordinary, mostly linear data. 2 is worth it only if the scaling is wanted anyway.
- 1 + 2 + 3 together: about 1.2 / 1.4 / 1.2. No simple change makes this move several times faster; the time is spread over many small steps.
- Where a fit runs into the deadline (airfoil, 810063), speed buys more search, not a shorter wait. Then "equal answers" can only be tested with a fixed amount of work.
- Not equal answers, so not listed: a lower limit for the few fits that do not converge (up to 54% of the fitting time), fewer pilots, fewer columns.

## Corrections after building it (23 December)
- **Rank 1 (scan) was wrong by my measurement:** the micro test built the conjugate matrix anew in every "now" call; the real code builds it once. True factor of the block 1.4, of a whole family fit 1.05 (44 finished sets, all identical). 1 - 3 together therefore about 1.1 - 1.15, not 1.2 - 1.4. DROPPED.
- **Rank 2 (`solve` without the weighted matrix) holds for the step,** measured as whole calls (diag/solve_replay.py): 1.31 airfoil, 1.15 / 1.35 family, 1.33 concrete. **In whole fits nothing is left of it:** median ratio 1.00 on family, linreg and laws (sum .96 - 1.01).

## 'units': scaled Gram matrix + rank 2 (notes/units.patch on the combined candidate; NOT part of it).
- Regression step alone, columns times random factors up to 10^+-6: same subset 44 of 171 / 75 of 186 (airfoil / concrete) now, 160 of 162 / 222 of 223 with the repair (results/diag/solve_units.txt; the calls come from each version's own fit).
- Paired against the combined candidate: 20 real folds error .1716 -> .1713, score higher in 8, lower in 4; 100 family sets 99 same answers; 20 linreg sets 20; 88 laws right 55 -> 55.
- The same real set in other units (diag/units.py, 12 sets x 3 changes): same equation 10 of 36 (a331ec8), 10 (combined), 12 (repair). The model itself is not free of units, so no search can pass this.

### Units or deadline? The control (12 sets x 3 refits each, results/diag/units_control.jsonl)
| | same equation: a331ec8 | combined | median change of the held-out error: a331ec8 / combined |
|---|---|---|---|
| other units | 10 of 36 | 10 of 36 | .004 / .005 |
| same units, other seed and time (x .8, 1, 1.25) | 20 of 36 | 20 of 36 | .000 / .000 |
| exact repeat (only the load of the host differs) | 9 of 12 | 8 of 12 | |

So units do change the equation, beyond seed and time; but even without them the equation differs in 16 of 36 refits. Worst in other units: airfoil .116 -> .347 (a331ec8), forest_fires .957 -> 122.9 (combined). Decision of the coordinator: the scaling stays on the list as a one-line repair for a later version, no further tests.

### forest_fires, error 122.9 (diag/forest_row.py): the bad rows lie INSIDE the training range
exp(cos(x8 x10) + cos(c x7) + exp(x11) + 1/(c + cos(c x10))): 2 of 104 test rows make 99% of the error (predicted 2,092 and 1,618, measured 0). Every column of both rows is within its training range, and the equation is proven finite there. It is a narrow peak on one training outlier (y = 1,091): the training row next to the worst test row has the same x10 and x11. The proof shows that an equation is finite, not that it is moderate between the data. It can happen in the original units too: the exact repeat of the combined fit gave .957 once and 122.9 once, a331ec8 122.9.

### Known search misses, reported by the session synthesis (results/near_ties/near.jsonl there), no work asked for
Seeds 842,136 (p 376) and 842,132 (p 122): exchanging one term for a strongly correlated neighbouring column scores up to 2.9 and 1.7 nats higher. The other 143 laws showed none.
