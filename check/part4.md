# Part 4b: does one prior act like today's equation and like ridge / lasso?
6,720 simulated sets, 168 cells, 12 inputs, all 4,096 subsets summed exactly; marks: part4_marks.md, committed before. Full tables and every failing cell: part4.txt. Rows not stored (5 MB): `python check/pure_blind.py run 4`, about 10 minutes, fixed seeds.

| mark | result | |
|---|---|---|
| A1 sparse, >= 10 rows per input: same inputs as today | 98.8% of 960 sets; right inputs 95.0%, today 94.9% | met |
| A2 same cells, error of the reported equation | 0 of 24 cells worse | met (*) |
| A3 dense, average against ridge / lasso | 27 of 56 cells worse | **failed** |
| A4 sparse, <= 3 rows per input | 12 of 32 worse | **failed** |
| A5 mixed | 29 of 56 worse | **failed** |
| A6 against the average of today's linear_only | 56 of 168 worse | **failed** |
(*) The floor of .001 hides a loss at S/N 10,000: 9e-5 against 2e-6.

Cells where an arm is worse than the better of ridge and lasso by more than 1.1 and 2 errors:
| arm | S/N .3 and 3 (84 cells) | S/N 100 and 10,000 (84 cells) |
|---|---|---|
| today, reported equation | 50 | 39 |
| linear_only, average | 23 | 29 |
| adaptive, average | 27 | 41 |
| the same with every count of inputs equally likely, 1 / (p + 1) / C(p, k) | **5** | 32 |

**Answer.** Sparse truth and many rows: yes, the same equation as today. Many effects and few rows: better than today's equation, but not like ridge or lasso.

**Where and why it fails**
1. **Too few terms at 1 to 10 rows per input, also at ordinary noise.** Dense, S/N 3, 2 rows per input: adaptive average .42, ridge .28; S/N .3, 10 rows: .39 against .26. Cause: the page's prior charges 1 / ((K+1)^2 (K+2)), once for the count and once more for "all of them plain". Over plain terms alone that is 1 / K^3. With every count equally likely (the form in my task) and nothing else changed: .28 and .26, and 5 failing cells instead of 27. It costs little where the truth is sparse (S/N .3, 30 rows: .034 against .027).
2. **Low noise.** The coefficient prior gives a coefficient at most the size of the noise. At S/N 10,000 and 2 rows per input the error is .03 (dense) and .0026 (sparse), against .0001 for ridge and .00001 for today's equation. No prior on the count repairs this (32 failing cells remain); the largest size, tau <= 1 and r <= 30, is the cause.
3. **The reported equation is not a predictor here:** worse than ridge or lasso in 80 of 168 cells; at half a row per input it is empty in nearly every set.
4. Averaging today's `linear_only` is no worse than adaptive in most cells: 52 failing cells against 68.

Limits: 12 inputs, not 100; normal inputs, plain terms, normal noise. The sums are exact, so these are failures of the prior; a search or sampler comes on top. The remedies in 1 and 2 are seen on the same data they were read from; they are no tested proposal.
