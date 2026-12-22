# The 3-nat gate of fast() (branch prior-mix)

`fast()` starts the full run only if some deeper state beats the shallow answer by 3 nats (T_BF). On 7 DEV draws it did not start although the truth scored higher (notes/prior_mix.md, section 6). Arm "open": gate removed, the full run always starts, warm-started at the best state so far. Prior and evidence unchanged.

**Update: with 600 s per fit and 12 GB the open gate recovers 2 of the 7 (section "Larger budget"). Below the 3 agreed for stage b, so closed; but its held-out error on these draws is about half of v2's.**

**Verdict at 300 s / 4.5 GB: do not remove the gate on its own. It recovers 0 of the 7, and 5 of them now die at the 4.5 GB cap.** The obstacle behind the gate is the deep move's memory, not the gate. With more frugal memory, 1 of those 5 is recovered. Stage b (120 new draws) and stage c (classic, wide, linreg) were conditional on the 7 improving and **were not run**; seeds 3,000-3,119 are unused by this work.

Code: `search_gate.patch` (applies to 7f6ec0d; -2 lines net, one constant fewer), `search_gate.py` (paired runner). Rows: `results/search_gate.jsonl`. `graph_eml.py` is unchanged.

## Stage a: 7 affected draws + 20 random finished ones
Same host, both arms back to back, order alternating, 3 at a time. Cap 300 s x 1.23 (host factor from the four fair_term reference runs of grid_v2.py), 4.5 GB. Times are first-host seconds.

| | n | v2 at 120 s | open at 120 s | v2 at 300 s | open at 300 s | over budget v2 / open |
|---|---|---|---|---|---|---|
| affected | 7 | 0 | 0 | 0 | 0 | 0 / 5 (memory) |
| controls | 20 | 7 | 6 | 7 | 7 | 1 / 2 |
| all | 27 | 7 | 6 | 7 | 7 | 1 / 7 |

- Gained 0. Lost 1 at 120 s (seed 2190, sparse_lin, p = 100, N = 1000: 40 -> 168 s, same answer), 0 at 300 s.
- Time where v2 had stopped at the gate: controls 3.3x (median of 10), affected 9.9x (median of 7, five of them cut by memory). Where v2 ran in full anyway: 1.1x (9 controls). All 27 together: 2.1x in total.
- The one affected draw that finished with a better score is 2119: +24.6 nats, both missing terms found, but as sin(c + x23) instead of sin(c x23), 0.03 nats below the truth. Not a strict recovery.
- Of the 10 controls where v2 had stopped at the gate, 2 reach a higher score (+3.0, +3.4 nats), neither correct.

## Is it the gate or the memory?
Diagnostic only: the 5 memory cuts again, open arm plus `deepmem2_trees_only.patch` from branch speed (label tables keep trees, not columns; smaller caches; same proposals), 4.5 GB, 1,100 raw seconds.

| seed | p | result | raw s |
|---|---|---|---|
| 2117 | 50 | **recovered** (the truth it missed by 175 nats) | 157 |
| 2029 | 100 | not recovered; +25 nats, still 22 below the truth | 679 |
| 2133 | 50 | not recovered; finds a formula 8.7 nats ABOVE the truth | 295 |
| 2039 | 100 | cut at 1,100 s | - |
| 2115 | 100 | cut at 1,100 s | - |

- So the gate does hide a recoverable truth, but only 1 in 7 here, and only with the memory fix. At p = 100 the full run is too slow even then.
- No v2 arm with the memory patch was run, so this says nothing about the patch's own cost or gain.

## Arm 2 (start unless the residuals look like noise)
Not built. It would still open the gate on the 7, since they are the draws with signal left, and would meet the same memory cap. It makes sense only after the deep move's memory is bounded. A noise ceiling without a tuned constant also needs an estimate of the noise level that does not depend on the model, which v2 does not have.

## Larger budget: 600 s per fit, 12 GB
The 7 affected draws only, one fit at a time, cap 600 s x 1.54 (host factor, re-measured) **per fit**; draws with y > 0 need two fits. Error = MAE to the noiseless truth / MAE of median(y_train) (notes/grid_mae.md, branch grid-mae): 0 perfect, 1 no better than a constant; a cut run scores 1. "in" / "ex" = in range / extrapolation. Seconds are reference-host seconds for the whole draw.

| seed | v2: in / ex | open: recovered, in / ex, s | open + memory patch: recovered, in / ex, s |
|---|---|---|---|
| 2029 | .63 / .41 | no, .55 / .19, 142 | no, .55 / .19, 478 |
| 2039 | .45 / .22 | **yes**, .08 / .13, 184 | cut at 600 s (1 / 1) |
| 2115 | .98 / 3.59 | no, 1.14 / 3.37, 318 | cut at 600 s (1 / 1) |
| 2117 | 2.23 / 1.10 | **yes**, .04 / .04, 97 | **yes**, .04 / .04, 104 |
| 2119 | .35 / .85 | no (near tie), .01 / .06, 50 | no, .01 / .06, 52 |
| 2126 | .17 / .02 | no, .17 / .02, 10 | no, .17 / .02, 10 |
| 2133 | .44 / 1.53 | no, .46 / .34, 193 | no, .46 / .34, 198 |

| 7 draws | recovered at 120 / 300 / 600 s | capped mean error in, at 120 / 300 / 600 s | capped mean error ex, at 120 / 300 / 600 s |
|---|---|---|---|
| v2 | 0 / 0 / 0 | .58 / .58 / .58 | .64 / .64 / .64 |
| open | 1 / 2 / 2 | .60 / .33 / .33 | .59 / .26 / .26 |
| open + memory patch | 1 / 1 / 1 | .60 / .53 / .46 | .59 / .50 / .38 |

- **Recovery: 2 of 7, below the agreed 3. Closed; stage b was not run.**
- All 7 finish with the open gate without the memory patch, none over 12 GB. The longest took 318 s, so 600 s was not needed here.
- The memory patch is not worth it at 12 GB: the same answer wherever both finish, 3.4x slower on 2029, and cut on both other p = 100 draws.
- Error drops clearly on 4 draws (2029, 2039, 2117, 2119), in extrapolation also on 2133; in range 2115 and 2133 get slightly worse.
- **These 7 were picked because v2 fails on them, so the error gain says nothing about an average draw.** The controls were not rerun at this budget and have no error column. Whether opening the gate lowers the error overall is open; it needs the paired run on new draws.
- 2115: the open gate finds a 9-root formula 64 nats ABOVE the truth, with an error no better than a constant. More search made the score better and the prediction not: an overfit under a noise model that does not fit (sd proportional to |f|, SNR 2).
