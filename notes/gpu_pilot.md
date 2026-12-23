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
