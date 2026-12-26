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
