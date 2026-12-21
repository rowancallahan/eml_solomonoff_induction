# Neural first guess for starts and proposals: no gain, stopped at the surrogate stage

Branch `neural-init`, from graph-v2 19b5e75 (code fbadc8b). Nothing was promoted: no full DEV run, no VAL run, holdout untouched (only its manifest was read, for the overlap assert).

**Verdict.** The net learns the prior well, but v2 does not need it. With the net plugged in, results are inside the A/A noise (v2 against itself with another chain seed). The reason is a ceiling,
not the net: on the random draws only 2 of 38 cases are search misses, so a better proposal has almost nothing to win at this budget.

## Setup
- Training tasks (`prior_data.py`): graph-v2's prefix code only, seeds >= 10^9, random constants, boxes, N, SNR, noise family. Roots are drawn by depth stratum (unconditioned, 56% are bare inputs).
- Net (`neural_net.py`): set encoder -> softmax over 6,164 (root shape, input assignment) outputs, exp-top and depth heads. 1,000 shapes cover 88% of the prior's roots. Inference is numpy.
- Use (`neural_hook.py`): `seed` = beam search on exact scores over the net's top 40 roots; `pool` = those roots forced into the proposal pool; `tilt` = a fixed extra weight per tree in the
  informed MH move; `small` = v2's depth-2 library replaced by the depth-1 one. `none:` = the same path without the net (control).
- Exactness (`neural_check.py`): with a strong random tilt the reported log ratios match empirical ones (5 pairs, within 4 se) and visits match posterior mass (.867 / .868).
- Mini-set (`bench_mini.py`): 40 rand-bench DEV draws (seeds 50000-50039) + 20 classic laws (1% noise, seed 0), fixed before any run, 30 s per case.

## Every variant (surrogate scores)
Nets, 2,000 held-out prior tasks, non-leaf true roots:

| net | tasks | train s | top-5 / 20 / 100 | exp-top acc | |
|---|---|---|---|---|---|
| DeepSets | 20k | 435 | .33 / .54 / .74 | .92 | |
| correlation bank | 20k | 114 | .33 / .53 / .72 | .88 | |
| DeepSets + bank | 20k | 490 | .33 / .53 / .72 | .91 | |
| set transformer | 20k | > 1080 | - | - | killed on cost, no result |
| correlation bank | 200k | 147 | .39 / .60 / .80 | .90 | used below |

Against v2's own screen (20k nets, 125 non-leaf roots, p <= 3, N <= 300; `neural_screen.py`): v2's pool holds .72 of the true roots, pool or net top-40 .73. At depth >= 3: .35 either way.
The net ranks better when there are several roots (top-20 .45-.48 vs .08 for v2's single-root score, which does not credit v2's pair tables) and worse when there is one (top-1 .17-.24 vs .68).

Plugged in (time = median seconds to within .5 nat of the best lp of any variant; +/- = cases better / worse in lp than base):

| variant | strict: random / 40 | classic / 20 | time | +/- | prior depth >= 3 (40): time, +/- |
|---|---|---|---|---|---|
| v2 base | 15 | 20 | 11.0 | | 10.3 |
| v2, other chain seed (A/A) | 14 | 19 | 11.2 | +9 -8 | 9.7, +2 -1 |
| net seed | 14 | 20 | 10.7 | +6 -3 | |
| net pool + tilt | 15 | 19 | 10.2 | +10 -6 | |
| net seed + pool + tilt | | | | | 10.9, +2 -2 |
| small + net seed | 14 | 16 | 3.8 | +11 -13 | |
| small + net seed + tilt (58 of 60 cases) | 14 | 15 of 18 | 3.7 | +10 -11 | 3.7, +3 -5 |
| small, no net (control) | 14 | 18 | 5.7 | +5 -12 | 5.3, +4 -7 |

(The 58-case row lost 2 classic cases to a time limit; on the same 58 cases base has 15 and 18.)

- Most of the `small` speed-up comes from the smaller library, not the net (11.0 -> 5.7 s without it, 3.8 s with it), and it costs recoveries.
- Ceiling (`neural_ceiling.py`, 38 non-law random draws): 14 solved by base; in 22 v2's answer already scores at least as well as the truth (mostly over-dispersed counts fitted as Poisson,
  low SNR or small N); in 2 the truth scores higher (seeds 50004, 50009). pool + tilt and small + net seed solve 50004; nothing solves 50009.

## Not done, and limits
- SVI guide initialisation: not run (graph-svi had found SVI a dead end; the ceiling applies to it too).
- The variants are flags in one branch, not one sub-branch each as briefed; they share all code and differ by one word.
- Nets were trained for minutes, not the allowed hour. More training may raise recall, but not the ceiling. One run per cell; differences of 1-2 cases are noise. The depth >= 3 test is judged by lp only.
- The ceiling is measured at rand-bench's shallow truths. Targets where v2 is known to miss the truth (Planck, relativistic) are not in the mini-set.

## Side finding for graph-v2
`run()`: `max(l[0].st, *path, key=...)` raises TypeError when the greedy path is empty (p > 12, stage 2). `max([l[0].st, *path], key=...)` fixes it (done on this branch). It crashed plain v2 on the
mini-set; rand-bench would have recorded such cases as failed "exit1" rows.

## Commands
    python prior_data.py 200000 tr.npz; python prior_data.py 4000 te.npz 100000000; python neural_net.py corr tr.npz te.npz 6000 200000 nets/corr_200k.npz
    python bench_mini.py corr_200k:pool+tilt 30 > results/mini_corr_200k:pool+tilt.jsonl; python bench_mini.py table base base2 corr_200k:pool+tilt
