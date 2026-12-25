# The refused cheaper tree: does it change any result?

Fault: with the level-2 library loaded, the search refuses a cheaper tree whose function (up to a + b t) is already stored with another tree. Patch: notes/patches/cheapest_tree.patch.
Files: results/cheapest_tree (touch.jsonl = first runs, rep.jsonl = repeats; cmp.py, truth.py, repcmp.py print the numbers; the scripts hold paths of the machine they ran on). Data: used-up development sets only.

| block | sets run | level 2 loaded | answer differs with the patch |
|---|---|---|---|
| nearly linear | 96 | 62 | 0 |
| laws without sin/cos | 205 | 200 | 17 |
| family (dev) | 23 | 15 | 1 |

The other family sets were not run: 5-12 inputs cannot load level 2 (by the code); for the rest the stored answer makes it very unlikely, not proven.

Laws right (terms reproduce the noiseless truth; error relative to what a linear fit leaves), of 200: 150 without, 149 with the patch at 1%; 166 / 167 at 3%; 185 / 185 at 10%. The limits were chosen after the runs, with no mark set beforehand.

Repeats of the 18 sets that differ (each version: same seed twice, three other seeds; 90 pairs, laws 85):
- log score with minus without the patch: equal in 55 pairs, higher in 23, lower in 12; median 0, mean +.01.
- right at 1%: 40 of 85 without, 39 of 85 with.
- The unpatched version repeats its own first answer in 28 of 36 runs with the same seed (time limit), the patched one in 22 of 36.
- The two large drops are not the patch: 850094 gives both answers under both versions (right 2 of 5 each); 850099 loses 9.8 under both with other seeds, and both answers are right.
- A steady effect in 3 laws, all 5 repeats: 850133 +.29, 850208 +.41, 850240 +.25. In 850133 and 850240 the answer becomes an `eml(..)` term: one coefficient fewer, harder to read.

Time: the median run is 4-8 s longer in the first runs (36 -> 40, 71 -> 78, 78 -> 86 s), with a budget of 170 s; not seen in the repeats (85 s both).

Conclusion: in the sets re-run, the fault changes neither the number of right laws nor the typical score; other stored results were not re-run. The patch makes the search follow the stated model; it is not a gain in accuracy.
