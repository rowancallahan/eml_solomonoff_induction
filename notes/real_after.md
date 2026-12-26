# Small effects of every input beside our equation, on the open real development sets
**Marks, written before any result of this comparison** (from the coordinator). Data: the 103 measured development sets, 101 of them loadable here (yacht and auto_mpg are not); the 21 former TEST sets are left out until the owner releases them. Stored equations (a331ec8), no new search.
Arms: A today's equation; B A + background after the search (true-sampler 79182506); C the "many small effects" line instead of the equation where it leads; D the average over linear equations; E A + D fitted to the residuals of A; F lasso on x.
1. B better than A over all sets: 80% interval of the paired difference in squared error (cap 1 per set) excludes 0.
2. At most 50 inputs: B at most .005 worse than A.
3. More than 50 inputs: the gap of B to F at most half the gap of A to F.

C, D and E carry no mark. **Known beforehand:** on 16 of the wide sets I have already seen A, D, F and a C with a slightly different threshold (notes/real_loss.md); B and E have not been run on any real set. B can act only under normal noise with linear output; elsewhere it is A.

# Result: TWO OF THREE MARKS MET, the third FAILED (505 folds, 101 sets; all tables: results/real_loss/after_report.md)
| mark | result | |
|---|---|---|
| 1. B better than A, all sets | -.009, 80% [-.014, -.006] | met |
| 2. p <= 50: at most .005 worse | -.005 (better) | met |
| 3. p > 50: gap to lasso at least halved | .092 -> .059, 36% closed | **FAILED** |

Mean squared error, cap 1 per set (difference to A, 80%):
| sets | n | A today | B background after | C line instead | D linear average | E A + D on residuals | F lasso |
|---|---|---|---|---|---|---|---|
| all | 101 | .557 | .547 (-.009 [-.014, -.006]) | .532 (-.024 [-.041, -.009]) | .584 (+.026 [+.004, +.051]) | .538 (-.019 [-.025, -.014]) | .576 |
| p > 50 | 18 | .647 | .614 (-.031 [-.050, -.017]) | .590 (-.056 [-.113, -.003]) | .554 (-.091 [-.131, -.058]) | .608 (-.038 [-.054, -.025]) | .555 |
| p <= 50 | 83 | .537 | .533 (-.004 [-.007, -.002]) | .519 (-.016 [-.033, -.004]) | .590 (+.052 [+.028, +.079]) | .522 (-.014 [-.020, -.010]) | .581 |

- **Absolute error:** same direction for B and C (all sets -.006 and -.018); E gains nothing over all sets (.000 [-.005, +.004]).
- **Why B falls short:** it can act only under normal noise with linear output, 252 of 505 folds, and is on in 99. About three quarters of its remaining wide gap (.045 of .059) lies in the 9 of 18 wide sets where it can act in at most one fold (ames_housing, QSAR-TID-10811, ASP-POTASSCO, nutrimouse, Allstate and four more).
- **C has the largest gain of the arms that keep or replace the equation, but an uneven one:** it wins .54 on kc1-numeric and .38 on nutrimouse, and loses .38 on ames_housing, .29 on CSM, .23 on Lisbon; the losses are folds with ln y noise. It gives up the equation.
- **D reaches lasso on wide sets and loses clearly on the others**: no general replacement.
- **Runaway folds** (more than 10 sd from the mean): A 11, B 11, C 14, D 8, E 11, F 8. None of the additions removes ours, because each keeps the equation; lasso has runaways as well.
- **Few wide sets:** 18 with p > 50 (19 with p >= N/5), of fields and sizes that differ a lot. Mark 3 rests on them.
- C, D and E had no marks; choosing among them now is choosing on seen data.

Open, in this order: a background for ln y noise and exp output (needs theory: behind exp it is not linear); a guard against runaways (notes/runaway_guard.md).
