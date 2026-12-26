# Can the prediction adapt as data get wider? (101 open development sets, exploratory)
## 1. Rows per input (n/p), from the stored rows (`real_width.py`, table: results/real_loss/width.md)
- Confirmed: our loss to lasso follows n/p (A - F: +.099, +.122, +.068, +.019, -.120, -.062 for n/p below 1, 1-5, 5-10, 10-30, 30-100, above). Rank correlation of A - D with n/p -.46, with p only -.30. Without its largest set every class keeps its sign; 10-30 is then about 0.
- Linear average below n/p = 10, our equation above: .533 (A .557, lasso .576). Switches 28 sets.
- **Choosing the cut on the other 100 sets gives 20 every time: .524, minus A -.032 [-.043, -.022].** Chosen on a random half, the gain on the other half is -.031 on average and never a loss in 400 splits.
- Not carried by single sets: cut 10 without its 3 largest gains still -.016. Largest loss: baseball-pitcher +.165.
- What this does not cover: the idea "n/p decides" and the list of cuts came from these same sets.

## 2. Weights from the data. **Marks, written before any result** (from the coordinator)
Arms S2, S3, W as in the head of `real_adapt.py`. Each is judged by itself on: (a) all sets better than A, 80% interval without 0; (b) p <= 50 at most .005 worse than A; (c) n/p < 10: gap to lasso at most .02. Three arms are three chances, so one pass is weaker than it looks.
**Expected, before the run:** the evidence decides about the noise model as well as about the mean. Where ln y noise fits better by many nats, S2 stays with the equation and S3 goes to the linear average on ln y, whose exponential can run away; that is why C fails. So I expect S2 and S3 to fail (c), and W to do better, because it is chosen by the squared error itself.
Not honest in W: the structure of our equation was found on all training rows, so the inner folds favour it. Honest inner folds need the whole search again, 5 x 120 s per fold, about 21 hours for all; not started. The inner folds are random, also where the outer ones go by object.

# Result of 2. FUTURE WORK: nothing here is adopted, the version stays final-v3-fix (owner's decision, 26 December, relayed by the coordinator)
505 folds, 101 sets; all tables: results/real_loss/adapt_report.md.
| mark | S2 equation / linear average on y | S3 also linear average on ln y | W stacking |
|---|---|---|---|
| (a) all sets better than A | -.021 [-.030, -.014], met | -.025 [-.041, -.013], met | -.021 [-.030, -.011], met |
| (b) p <= 50, at most .005 worse | -.012, met | -.022, met | -.013, met |
| (c) n/p < 10, gap to lasso at most .02 | +.037, **FAILED** | +.019, met by .001 | +.047, **FAILED** |

| squared error | sets | A | D | lasso | S2 | S3 | W | cut n/p = 10 |
|---|---|---|---|---|---|---|---|---|
| all | 101 | .557 | .584 | .576 | .536 | .530 | .536 | .533 |
| n/p < 10 | 28 | .626 | .539 | .525 | .562 | .544 | .572 | .539 |
| n/p 10 to 30 | 20 | .506 | .493 | .486 | .501 | .509 | .484 | .506 |
| n/p >= 30 | 53 | .540 | .642 | .637 | .534 | .531 | .537 | .540 |

- **S3 meets all three marks, but (c) hangs on one set.** Without analcatdata_chlamydia (S3 .191, lasso .898) the gap is +.046; leaving out one set puts it above .02 in 6 of 28 cases, and its interval is [-.025, +.062]. Three arms were tried. This is a candidate, not a result.
- (a) does not hang on one set: without the best one S3 still gives -.018 [-.030, -.008], S2 -.017, W -.019. Absolute error agrees: S2 -.012, S3 -.019, W -.006 over all sets.
- **My expectation was wrong for S3** (I expected it to fail (c)), right for S2. The feared loss is there all the same: ames_housing .469 -> .850, where the linear average on ln y runs away behind exp. W did not do better than the evidence.
- **Why C fails and what averaging repairs:** the evidence judges the noise model together with the mean. Where ln y noise fits better, S2 cannot leave the equation although D predicts y better; S3 can, but only for a linear model in ln y. So S2 avoids C's large losses (ames_housing stays at .469) but gains nothing on such sets either; S3 brings the loss back. The evidence is also rarely undecided: S2's weight lies between .05 and .95 in 13% of the folds, S3's in 22%, W's in 61%.
- W: worst case california_house_price .396 -> 1.000, a runaway prediction of D that the inner folds did not show. Its inner folds favour the equation (structure not searched again), so W is not judged fairly here; the honest version costs about 21 hours and was not run.
- Runaway folds: A 11, S2 11, S3 12, W 10. No average removes them.
- Cost: S2 one linear fit, median 1 s, at most 59 s; W median 5 s, at most 183 s.
- The fixed cut on n/p does as well as any of them over all sets and better at n/p < 10, but it was found on these sets.

**If this is taken up:** S3 as the one arm, with a guard for the exponential of the linear part (notes/runaway_guard.md), marks fixed first, on a new sealed test. The equation and its terms stay as they are; the output has to say what weight each part had.
