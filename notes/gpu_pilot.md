# GPU pilot: does a GPU find equations that our CPU search misses, per minute of wall time?
diag/gpu_pilot.py, the same file on CPU and CUDA. No GPU run yet. **Rule for the laws, arms and pass limit below were committed before any run of an arm on these laws.** Version of 24 December, for the new default (a331ec8 + notes/main_next.patch of branch synthesis; prior share w = 1/2). The first version, for a331ec8, is at the end as history.

## Arms, 600 s of wall time per equation each
- **1 Soft exp-minus-log trees:** complete binary trees of depth 4, node = exp(u) - ln|v|, u and v = a + b (soft choice among 1 and all inputs) + c (soft gate) child; 10,000 starts at once, Adam, temperature 1 -> .1, choices fixed in the last third; hardened. The inputs are a linear part beside the tree. Cannot represent sin or cos.
- **2 Hard trees from our prior:** forests of 1 - 4 roots (each a plain input with probability w, else drawn from the grammar; up to 15 symbols, no exp output), evidence exact in batches of 200,000.
- **4 The CPU method** (fit1, normal noise, one core), which stops by itself. For information.
- **5 The same with restarts** from new seeds until the 600 s are used, best score counts. **This one decides.**
- Arms 1 and 2 share the last step (15% of the time): the 40 best structures, each also without offsets and without constants, scored exactly by our own model on the CPU, the 5 best cleaned, the best one proven finite is the answer. Arm 3 (all pairs of inputs) was dropped on a CPU rehearsal.

## Laws (diag/gpu_pilot_dev.json; rule in diag/gpu_pilot_dev.py, committed in cf58e860 before its fits)
Open laws 850,000-850,359 only. Up to 14 search misses of the new version (truth proven finite and more than 3 nats above its answer in 110 s), those without sin / cos first (up to 7), and 6 laws it finds; always the lowest seeds.
Outcome: of the 139 laws a331ec8 missed, 37 are search misses of the new version (8 without sin / cos), so all 14 places are filled, 7 + 7. 15 of the 20 laws are also in the first list. The fits of the choice are in results/gpu_pilot/new_choice_fits.jsonl. They used other random seeds than arms 4 and 5, so some of the 14 may be found by those: chance, not progress.

## Pass limit
- "Found" = the score of the answer is at least the truth's score - 1 nat.
- **Arm 1 or 2 passes** if it finds at least 3 laws that arm 5 misses, and in total at least as many as arm 5. Otherwise dropped.
- The misses are chosen because our method failed on them, which favours the other arms. A pass is a reason for a test on fresh laws, not a result.
- Arms 4 and 5 are finished and committed ungraded before any GPU row is seen.

## The GPU job
On any machine with this repository; the pack holds code and data, so the GPU machine needs no access to GitHub:
```
bash diag/gpu_job.sh pack gpu_pilot.tar.gz
```
On the GPU machine (A100, driver 580 or newer, about 10 GB of disk, internet for pip), in pieces of about an hour or less:
```
tar xzf gpu_pilot.tar.gz
bash gpu_pilot/diag/gpu_job.sh run OUT K N [arm]
```
= laws K, K + N, .. of the 20 (K may be a list), arms 2 and 1, or only one.

| piece | content | about |
|---|---|---|
| `0 20` | **first, before anything else is paid for:** check on real CUDA and one law per arm | 25 min |
| `1,2 20`, `3,4 20`, .. `17,18 20` | two laws per arm each, 9 pieces | 45 - 50 min |
| `19 20` | the last law | 25 min |

- A piece checks files, driver and Python, makes the venv, runs `check` (about 1 min), then its fits, and leaves OUT/gpu_piece_K_of_N.tar.gz in every case, also after an error or at its time limit (its fits + 25 min; HOURS=.. changes it). The same command resumes on the same disk; on another machine the piece is simply repeated and the interrupted file left out.
- Several pieces on one machine share the venv: set-up is paid once.
- AFTER="sudo shutdown -h now" ends the machine: **only if OUT is on a disk that survives.**
- Every row holds GPU model, driver, torch, CUDA, settings, hash of the pilot and trees per second.

Back here, then the verdict (arms 4 and 5 are fitted beforehand on CPU):
```
CODE=.. GAUDIT=.. python diag/gpu_pilot.py join gpu_rows.jsonl gpu_piece_*.tar.gz
CODE=.. GAUDIT=.. python diag/gpu_pilot.py report gpu_rows.jsonl results/gpu_pilot/new_arm4.jsonl results/gpu_pilot/new_arm5.jsonl
```
`join` refuses missing or double laws, and different GPU models, settings or versions within an arm. Different drivers are listed only.

**The pilot still runs main-next. It moves to the repaired version if that is adopted; then arms 4 and 5 and perhaps the choice of laws are done again before any GPU run.**

## Tested without a GPU
- `check` on CPU: evidence equal to Model.score within .001 nats on 1,950 forests, prior equal on 1,948 (the other two hold a repeated subtree, which is cheaper); 858 hardened soft trees have the values of the tensor code.
- diag/gpu_traps.py: every tensor of arms 1 and 2 names its device; float32 throughout; loss and evidence run on fake CUDA tensors, which raise on mixed devices; peak memory of a full batch 3.4 GB (arm 2) and 1.4 GB (arm 1), measured on CPU.
- The installed torch 2.16.0 (CUDA 13.2) holds code for the A100 (sm_80).
- Pieces: `0 20`, `1,2 20` and a killed and repeated `3 20 2`, on CPU at 20 s, from the packed file (the venv was one made before); `join` refuses missing laws, double laws and two GPU models, and accepts a complete set (filled up with made-up rows).
- Rehearsal from an empty folder: clone, pack, unpack, new venv, all arms at 20 s on 2 laws; a fit killed in the middle and resumed; time limit; no GPU -> stops at once.

## Found by these tests and repaired
- Hardened trees with redundant constants: the exact scorer refused them all. Now in a form without redundancy.
- exp cut off inside a tree, but not in the exported equation. Such trees are now invalid.
- After a killed job its fit ran on by itself, and a second job could start beside it. Now a lock; `report` refuses a law twice, missing laws and mixed time limits.
- numpy 2.5 needs Python 3.12, rented machines often have 3.10: the job then gets Python 3.13 through uv.

## Untested until there is a real GPU
- Everything that runs on CUDA itself: speed, real memory, the backward pass and Adam, random numbers and `multinomial` with 3 million draws, small batched `linalg.solve_ex` and `qr`, `nonzero` in the stack (255 waits per batch: may leave the GPU idle).
- The driver check (reads nvidia-smi), and the fallback TORCH=... for old drivers: the index of pytorch.org is not reachable from here.
- Python through uv. AFTER="sudo shutdown ..." on a real machine.
- Whether the GPU machine's CPU is slower than ours: the last step of arms 1 and 2 runs there.

## Deviations of the first GPU run (24 December, written before any of its rows was seen here)
Run by the coordinating session on a rented account whose access ended the same morning.
- It runs on main-next, before the verdict on the repair of peel's starts. That is the version of the committed arms 4 and 5 (new_arm4, new_arm5), so the comparison is sound, but it says nothing about the repaired version.
- GPU: NVIDIA L4, 24 GB, driver 580.196.07, torch 2.16.0+cu132; not an A100. A miss is a miss for this GPU at 600 s.
- One job per law and arm by another wrapper instead of gpu_job.sh; `check` passed once on CUDA (reported), not before every job. Files of rows instead of pieces: `join` takes them with the same refusals.
- Rules, laws and pass limit unchanged.

## Result as reported by the coordinating session (24 December, 09:10 UTC; the rows are not here yet, to be checked)
40 rows joined, one GPU model (L4), one driver, longest fit 519 s. "Found" of 20: arm 1: 0, arm 2: 10, arm 4: 6, arm 5: 6.
**Arm 2 (hard trees from our prior) PASSED:** 6 laws that arm 5 misses (850,007, 850,018, 850,025, 850,034, 850,050, 850,165), 2 lost (850,008, 850,010). **Arm 1 (soft trees) dropped.**
- 14 of the 20 laws were chosen because our search failed on them. The pass is a reason for the test below, no more.
- **Alone, arm 2 is probably not better on laws that were not chosen.** It found 6 of the 14 misses and lost 2 of the 6 others. If those rates held where our search finds about 65% (candidate on 240 laws, right answers): +.35 x 6/14 = +15 points, -.65 x 2/6 = -22 points. Very rough, from 14 and 6 laws. As an extra start it can add without losing, except for the time it takes.
- 5 of the 6 new laws hold sin or cos, 1 does not.
- Not separated: the idea (drawing millions of whole equations), the hardware (GPU) and the machine (another CPU for the last step).

## Plan of a confirmation on fresh laws (nothing run)
**Question 1, needs no GPU: do starts drawn from the prior help our search in the same time on one core? Question 2, only after a yes: does the GPU add enough?**
- **Laws:** 100 new ones from the generator, seeds 871,200-871,499 (kept free by the auditor; to be drawn and handed out by the auditor), truths closed until all rows are in. The 50 lowest seeds with sin / cos and the 50 lowest without, reported apart. 300 rows. No law chosen by outcome. Version: main-next with the repair if that is adopted.
- **Arms, one after the other on the same host, one core, the same total time T = 600 s:**
| arm | what |
|---|---|
| 5 | our search with restarts, as in the pilot |
| 6 | arm 2's screen for T / 4, its 5 best equations as extra starts of peel, improved after our own starts; restarts for the rest of the time |
| 2c | arm 2 alone on the CPU for T |
| 6g | as 6, the screen for T / 4 on a GPU, all the rest on the same CPU host as the other arms |
- T / 4 is the one new number; it is fixed now and not tuned. The same screen feeds 6 and 6g, only the device differs.
- **Order, so that money is spent last:** (a) 5, 6, 2c on CPU hosts: 100 x 3 x 600 s = 50 core hours, 1.6 hours on eight hosts with 4 fits at once. (b) 6g only if 6 is ahead of 5, or if 2c shows that the CPU screen draws too few equations: 100 x 150 s = 4.2 GPU hours of screening, the climb on CPU hosts.
- **Marks, to be fixed before the draw, my proposal:** right answers (audit grade), 80% interval, flat. "Starts from the prior help": 6 against 5, whole interval above 0 and estimate at least 3 points, error not worse by .01. "The GPU is worth it": 6g against 6, the same. "Found" by score only beside it.
- **What 100 laws can show:** if 6 adds 6 laws and loses 1, the interval is about +2 to +8 points; with 3 against 1 it is open. Half of the laws per group is too few for a mark of its own; the groups are described only.
- **Free first look, development only, no claim:** arm 2 for 600 s on one CPU core on the same 20 pilot laws (3.3 core hours). If it also finds most of the 6, the gain is the idea and not the GPU, and step (b) can probably be dropped.
- Equal wall time is not equal cost: a GPU machine costs more than one core. If the GPU helps, the same money on more CPU cores (arm 6 on 4 or 8 cores) belongs beside it.

## First look: arm 2 on one CPU core (reported by the coordinating session, 24 December 11:01 UTC; development only)
Same 20 laws, 600 s, --batch 50000, three fits side by side: found 6 (GPU 10, arm 5 6). New against arm 5: 850,034 and 850,165; the GPU has these two and four more. Median 32,300 forests a second against 1,329,000 on the L4, 41 times fewer. Together with arm 5: 8 with the CPU screen, 12 with the GPU.
**So mostly the number of trees counts, less the idea.** This changes the plan above:

- **Expected gain, rough** (new laws among the 14 misses, times the 35% our search misses): CPU screen of 600 s 2/14 x 35 = 5 points; of 150 s less, perhaps 2 - 3; GPU up to 6/14 x 35 = 15 points for 600 s. 150 s on the L4 draw about 200 million forests, on one core 5 million. The time taken from our own search is not subtracted.
- **Chance that the proposed mark is met** (80% interval above 0 and estimate at least 3 points; in brackets: interval above 0 only), by the true shares of laws only the one or only the other has right:
| only with screen | only without | 100 laws | 200 | 400 |
|---|---|---|---|---|
| 3% | 1% | 23% (45%) | 20% (58%) | 16% (81%) |
| 5% | 1% | 54% (69%) | 63% (90%) | 78% (98%) |
| 10% | 2% | 87% (88%) | 98% (99%) | 100% |
| 15% | 2% | 99% (99%) | 100% | 100% |
- **A gain of 2 points from a CPU screen can't meet the mark at any size** (it is below the 3 points we ask for), and to show that it is above 0 takes about 400 laws. So the CPU-only step (a) is not worth its 50 core hours as planned.
- **Changed proposal:** (1) first make the screen cheaper on one core, on open laws, prior unchanged: how many of the drawn forests are repeats, and what scoring each only once saves. (2) If one core then reaches about ten times as many forests, the plan above as it stands. (3) If not, test arm 6g against arm 5 directly on 100 laws: an expected gain near 10 points is seen there with about 87%; the CPU screen (arm 6) then runs beside it as a description without a mark.

# History: the first version, for a331ec8 (23 December). Its arm 4 rows stay as information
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

## Recount from the raw rows (branch fluid-rows 7e67689, 24 December)
The same as reported: arm 1 found 0 of 20 (dropped), arm 2 found 10 of 20 (new 850007 850018 850025 850034 850050 850165, lost 850008 850010: passed the screen), arms 4 and 5 found 6 each. Arm 2 on one CPU core: 6 of 20 (new 850034 850165, lost 850008 850010). The 40 single files and the joined file agree. The GPU rows come from the script of ce539964, the CPU rows from 3927b421; the two differ only in reading .jsonl files when joining. The scores are taken as the machines wrote them, not computed again here.
