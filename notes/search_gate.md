# The 3-nat gate of fast() (branch prior-mix)

`fast()` starts the full run only if some deeper state beats the shallow answer by 3 nats (T_BF). On 7 DEV draws it did not start although the truth scored higher (notes/prior_mix.md, section 6). Arm "open": gate removed, the full run always starts, warm-started at the best state so far. Prior and evidence unchanged.

**Verdict: do not remove the gate on its own. It recovers 0 of the 7, and 5 of them now die at the 4.5 GB cap.** The obstacle behind the gate is the deep move's memory, not the gate. With more frugal memory, 1 of those 5 is recovered. Stage b (120 new draws) and stage c (classic, wide, linreg) were conditional on the 7 improving and **were not run**; seeds 3,000-3,119 are unused by this work.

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
