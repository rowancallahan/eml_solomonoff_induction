## New function forms, classic conditions (rand-bench-2 `48f8bbb`, notes 1b)
The direct test of tuning on the classic list: forms not in it, written before any run, same conditions (N = 300, 1% and 5% noise, 3 seeds). 35 forms are used; five of the 40 are dropped for holdout overlap and are not shown. Recomputed here from `results/new_forms_diag.jsonl` and `results/classic_diag.jsonl`.

| list | forms | runs | strict | 1% noise | 5% noise | search misses | prior | likelihood | criterion |
|---|---|---|---|---|---|---|---|---|---|
| classic | 40 | 240 | 209 (87%) | 107/120 | 102/120 | 7 | 16 | 8 | 0 |
| new forms | 35 | 210 | 163 (78%) | 85/105 | 78/105 | 35 | 10 | 1 | 1 |

The change is in the kind of miss: search misses go from 7 to 35, i.e. the truth has the higher posterior and v2 does not find it. That is consistent with the search (moves, starts, pool, stopping) being tuned on the classic list. Caveats: the forms were chosen by the same agent that ran the test; the note's p-values include the dropped forms, so they are not quoted.

## Fair added linear term (notes 1c)
law + b x1 with sd(b x1) = sd(law), noise 5% of the law, 40 laws x 3 seeds; **102/120 without the term, 47/120 with it** (55 lost, 0 gained).

| | n | without | with | search | prior | likelihood |
|---|---|---|---|---|---|---|
| all | 120 | 102 | 47 | 32 | 9 | 32 |
| law's nonlinear part / noise sd < 1 | 12 | 12 | 1 | 2 | 2 | 7 |
| 1-3 | 36 | 29 | 11 | 8 | 5 | 12 |
| >= 3 | 72 | 61 | 35 | 22 | 2 | 13 |

By the MAP without the term: exp top 44 -> 10 (20 search, 1 prior, 13 likelihood); linear top 58 -> 37 (7, 5, 9). The exp top is what breaks (split chosen after the run). **The older "+1.5 x1" result (34 -> 11 of 40) is confounded** and exaggerated the loss: the term's size relative to the law was not controlled.

## SRBench, noise 0, longer budget (srbench `d1d6742`)
54 problems, seed 0, strict SRBench check.

| method | budget | strict | clean | R2 > .999 |
|---|---|---|---|---|
| graph-v2 (`v2b`) | mixed, see below | 33 within 600 s; 34 with one run at 1800 s | 33 (mixed row) | 48 (mixed row) |
| BMS | 600 s on all 54 | 20 | 23 | 40 |
| Operon | 600 s on all 54 (stops itself at ~200 s) | 14 | 21 | 31 |

**v2's row is assembled, not one run:** the 19 solved at 120 s are assumed to stay solved, the other 35 were rerun at 600 s, and 3 of those at 1800 s (one solved, at 1254 s). v2 was never run at 600 s on all 54. One seed, one noise level.

## Candidates, none merged into graph-v2

**The fixed suites are development sets.** Every method choice was made while looking at them, so a candidate's gain on a suite it was built from is in-sample and says nothing about new data. No candidate here has a holdout result; VAL seeds were not read for this report.

| candidate | branch / commit | gained / lost vs fbadc8b | lines | status |
|---|---|---|---|---|
| search c5 | search b27c4a0 | full suites (sanity, odd, poisson, wide, classic): 15 / 3; built from a 17-run miss suite drawn from these suites (in-sample) | `graph_eml.py` 401 -> 420 | not merged |
| speed | speed 9cc5312 | SRBench 54 exact 18 -> 25 (8 / 1), from fewer 120 s caps; chain-seed check (7 problems x 5 seeds) 30/35 -> 25/35, due to the LM chunk restarts | 499 total (fbadc8b 500) | **not eligible** (recovery gets worse); a safe version is in progress (coordinator) |
| zs-codes: merged mass only | zs-codes 15a212f | surrogate only: 0 / 0 (sanity 80, classic-60, rand-40); reporting change | n/r | not merged |
| zs-codes: merged + Zellner-Siow | zs-codes 15a212f | surrogate: 3 / 1 (classic +1, random +2, sanity -1); full-suite `zsm_*` rows named in the note are not pushed | n/r | not merged |
| zs-codes: merged + exact codes | zs-codes 15a212f | surrogate: 0 / 3 (classic -1, random -2) | n/r | not merged |
| zs-codes: merged + ZS + codes | zs-codes 15a212f | surrogate: 0 / 1 (sanity -1); earlier full suites 9 / 10 | +83 (583) | not merged |
| noise ebsnapP | noise e3c10cf | SRBench 54 x 2: 24 -> 42 of 108 (19 / 1); autofe SNR 10: 44 -> 36 of 60 (computed here against `v2_autofe200`; the coordinator reports 40 -> 36 and Brier .314 -> .348, which I could not reproduce from pushed files) | n/r | replaced by ebsnapS |
| noise ebsnapS | noise-ebsnapS 96e1ff1 | structure and masses from the g = N search, EB g only for snaps; no results yet | n/r | running |

Gained / lost for noise is computed here from `results/noise_*_{base,ebsnapP}.jsonl`, for speed SRBench from `results/speed/srb54_*.jsonl`; the rest is from the branch notes. zs-codes counts are net per suite, so run-level flips may be larger.

## Random equations (rand-bench-2 `fdca969`)
From `notes/rand_bench_2.md`; graph-v2 `7f6ec0d`.

Like for like (A vs B on the same draws):

| comparison | n | A | B | only A | only B |
|---|---|---|---|---|---|
| classic conditions, original vs rand_classic jitter | 78 | 67 | 65 | 3 | 1 |
| classic conditions, original vs every inner constant jittered | 78 | 61 | 55 | 7 | 1 |
| random well-specified draws, original vs jittered constants | 84 | 32 | 31 | 2 | 1 |
| same, SNR >= 10, N >= 200, without the extra linear term | 23 | 18 | 18 | 0 | 0 |
| same, with the extra linear term | 9 | 2 | 2 | 0 | 0 |

(Superseded by the fair test above; the +1.5 x1 cell is confounded.) One condition changed at a time (40 laws, 5% noise, N = 300; base 34/40): adding 1.5 x1 gives 11 (23 lost); SNR 2 gives 19; N = 50 gives 24; 7 distractors 32; SNR 10 35. The note concluded from it that the gap comes mostly from conditions. The split that isolates the linear term was chosen after seeing the data. This supersedes part 1's claim that Monod / Hill fail when constants are jittered.

Miss classes on 220 finished well-specified draws (126 misses): 8 criterion (a scoring bug in the harness, since fixed), 26 search (truth scores higher than the MAP), 45 prior, 47 likelihood. So 92 of the 118 real misses (78%) are the posterior preferring another formula; more search cannot fix those. Rational truths: 0 search misses, 25 target misses.

graph-v2 vs PySR on 102 well-specified draws, strict / numeric (refit max error < 1%); output of `rand_base_report.py`, which I ran at this commit. PySR ran with a 60 s budget.

| family | n | v2 (up to 300 s) | v2 counted only if <= 60 s | PySR (60 s) |
|---|---|---|---|---|
| law | 17 | 8 / 11 | 4 / 5 | 7 / 8 |
| lin_odd | 17 | 0 / 2 | 0 / 2 | 1 / 2 |
| mult_log | 17 | 9 / 9 | 4 / 4 | 12 / 13 |
| periodic | 17 | 9 / 11 | 8 / 10 | 4 / 9 |
| rational | 17 | 1 / 8 | 0 / 4 | 0 / 8 |
| sparse_lin | 17 | 15 / 15 | 12 / 12 | 9 / 12 |
| **all** | 102 | **42 / 56** | **28 / 37** | **33 / 52** |

At up to 300 s v2 is ahead (15 draws v2 only, 6 PySR only, sign test p = .078, not significant). **At equal 60 s v2 is behind: 28 vs 33 strict, 37 vs 52 numeric.** PySR's strict count over any Pareto-front member is 53, so its model selection loses 20 truths it had found. v2 median 47.7 s, 18 draws over budget.
