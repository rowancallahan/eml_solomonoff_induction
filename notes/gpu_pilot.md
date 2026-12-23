# GPU pilot: does a GPU find equations that our CPU search misses, per minute of wall time?
One file, diag/gpu_pilot.py, the same on CPU and CUDA. Written and tested on CPU only; no GPU run yet. **The rules and the pass limit below were committed before any GPU run.**

## Arms, 600 s of wall time per equation each
1. Soft exp-minus-log trees: complete binary trees of depth 4, node = exp(u) - ln|v|, each of u, v = a + b (soft choice among 1 and all inputs) + c (soft gate) child; 10,000 starts at once, Adam, temperature 1 -> .1, choices fixed in the last third; hardened. The inputs are a linear part beside the tree.
2. Hard trees: forests of 1 - 4 roots drawn token by token from our prior (up to 15 tokens, no shared subgraphs, no exp output), evidence of the linear coefficients exact in batches of 200,000.
3. Wide data: greedy forward selection over f(x_i) g(x_j), all pairs, f and g among x, x^2, 1/x, ln, sqrt, exp.
4. a331ec8 (fit1, normal noise) on one CPU core.

Arms 1 and 2 share the last step (15% of the time): the 40 best structures, each also without offsets and without constants, scored exactly by a331ec8's own model on the CPU, the 5 best cleaned, the best one proven finite is the answer. Every answer is an equation of our model with its exact score.

## Data (diag/gpu_pilot_dev.json, chosen by the rule in diag/gpu_pilot_dev.py)
- 20 of the open laws 850,000-850,359: 14 search misses of a331ec8 (wrong in the test, truth scores more than 3 nats higher), 7 without and 7 with sin / cos, and 6 answered rightly; always the lowest seeds.
- 10 wide family sets, p 508 - 927: the lowest seeds from 810,000 with p > 500. Nothing sealed.

## Pass limit
- "Found" = the score of the answer is at least the truth's score - 1 nat (an answer that scores higher than the truth counts).
- **Arm 1 or 2 passes** if it finds at least 3 of the 20 laws that arm 4 misses, and in total at least as many as arm 4 (my reading of "loses none in total").
- **Arm 3 passes** if the mean squared error on the 10 wide sets is at least .01 lower than arm 4's.
- Otherwise dropped. `report` applies this.

## What to expect
- Arm 1 cannot represent sin or cos (real exp and ln only), so it can win on at most 7 of the 14 misses.
- The 14 misses are chosen because a331ec8 failed on them. That favours every other arm; the total and the 6 other laws balance it only in part. A pass is a reason for a fair test on fresh laws, not a result.
- The CPU method already scans all products and ratios of two inputs; arm 3 is new only in its other forms. It needs no GPU (see below).

## Commands
```
git worktree add ../gaudit origin/grid-audit       # data and audit/family.py
export GAUDIT=$PWD/../gaudit
python diag/gpu_pilot.py check                      # 1 min; screen against exact score, on the device
for k in 1 2 3 4; do python diag/gpu_pilot.py run --arm $k --seconds 600 --out arm$k.jsonl; done
python diag/gpu_pilot.py report arm?.jsonl
```
Needs torch, numpy, scipy, sympy. Arms 1 and 2: 3.4 h each at most; arm 4 (5 h) needs no GPU and can run elsewhere, but on the CPU of the GPU machine the comparison is cleaner. Resumable. If memory runs out: --batch. The device, memory and trees per second are printed with every equation.

## Rehearsal on CPU, 60 s per equation, one core per arm (after the rules above; results/gpu_pilot/)
Arm 1 smaller: 100 starts at once, depth 3, 300 steps. Arm 2: batches of 4,000. It tests the code; for arms 1 and 2 it says nothing about a GPU yet.

| | found, of 20 | not found by arm 4 | higher score than arm 4 | speed on one core |
|---|---|---|---|---|
| arm 1 | 0 | 0 | 3 (850005, 850129, 850203) | about 40 starts / s |
| arm 2 | 2 | 1 (850029) | 3 (850005, 850018, 850029) | about 30,000 forests / s |
| arm 4 | 4 | - | - | - |

**Arm 3 is decided without a GPU: dropped.** It ends by itself after .1 - 3.8 s on one core (p 508 - 927), so a GPU would give the same answers a little sooner. Mean squared error .240 against .213 for arm 4 in 60 s; it scores higher than arm 4 on none of the 10 sets. At 4,251 inputs the scan of all pairs takes 14 s on one core in all (1.1e9 candidates in 3 steps, 1.1 GB; big.txt). The pair scan is not the bottleneck; the choice of a good set of terms is.

Checks of the code (`check`): evidence of 962 constant-free forests equal to Model.score within .001 nats; hardened soft trees have the values of the tensor code. Positive control for arm 1, three laws that are exp-minus-log trees, 45 s: finds 2 of 3 at depth 3; 1/(x1 + x2) is missed by 44 nats. Not tested: CUDA.

## Decisions before the GPU run (coordinator, 23 December)
- Arm 3 is dropped on the CPU rehearsal. Order on the GPU: check, arm 2, arm 1.
- "Loses none in total" = finds at least as many of the 20 as arm 4.
- Arm 4 runs on the CPU host of search-additive with the final 600 s, four laws at a time (four reference jobs at once take 18.7 s each, one alone 18.5 - 18.9 s, so no handicap), through diag/gpu_pilot_arm4.py, which calls one() of the unchanged pilot. Committed ungraded, before any GPU row is seen: results/gpu_pilot/arm4.jsonl.

Arm 4 done (20 of 20 rows, ungraded, scores not read). **It does not use its time:** it stops by its own rule after a median of 70 s (18 of 20 laws under 250 s, longest 564 s). So "equal wall time" gives arms 1 and 2 up to ten times what arm 4 spends. Open question to the coordinator, before any GPU row: leave it (the CPU method as it is) or fill the rest with restarts from other seeds.

**Decided (coordinator, before the run and before any GPU row): (b) decides.** (a) arm 4 as it is (arm4.jsonl) is only reported beside it. (b) arm 4 with restarts from seeds 0, 1, 2, ... until the 600 s are used, no new start with under 30 s left, best score counts (diag/gpu_pilot_arm4b.py, results/gpu_pilot/arm4_restarts.jsonl). `report` takes the file of arm 4 it is given: (b) for the verdict. Limit of (b): the seed changes only the chains; the regression move has no randomness, so restarts explore less than their time suggests.

(b) done: 20 of 20 rows, 576 - 597 s used per law, 2 - 30 starts. Ungraded, scores not read. For the verdict: `python diag/gpu_pilot.py report arm1.jsonl arm2.jsonl results/gpu_pilot/arm4_restarts.jsonl` (its last line, arm 3, needs rows of the wide sets and stops with a KeyError: arm 3 is dropped, the lines of arms 1 and 2 are printed before).
