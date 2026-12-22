## Candidates, none merged into graph-v2

**The fixed suites are development sets.** Every method choice was made while looking at them, so a candidate's gain on a suite it was built from is in-sample and says nothing about new data. No candidate here has a holdout result; VAL seeds were not read for this report.

| candidate | branch / commit | gained / lost vs fbadc8b | lines | status |
|---|---|---|---|---|
| search c5 | search b27c4a0 | full suites (sanity, odd, poisson, wide, classic): 15 / 3; built from a 17-run miss suite drawn from these suites (in-sample) | `graph_eml.py` 401 -> 420 | not merged |
| speed | speed 73d65d3 | SRBench 54 exact 18 -> 25 (8 gained / 1 lost; most of it is fewer 120 s caps, 29 -> 14); classic 0 / 0; odd 1 / 1; sanity 0 / 0 | 499 total (fbadc8b 500) | not merged |
| zs-codes: merged mass only | zs-codes 15a212f | surrogate only: 0 / 0 (sanity 80, classic-60, rand-40); reporting change | n/r | not merged |
| zs-codes: merged + Zellner-Siow | zs-codes 15a212f | surrogate: 3 / 1 (classic +1, random +2, sanity -1); full-suite `zsm_*` rows named in the note are not pushed | n/r | not merged |
| zs-codes: merged + exact codes | zs-codes 15a212f | surrogate: 0 / 3 (classic -1, random -2) | n/r | not merged |
| zs-codes: merged + ZS + codes | zs-codes 15a212f | surrogate: 0 / 1 (sanity -1); earlier full suites 9 / 10 | +83 (583) | not merged |
| noise ebsnapP | noise 35c7325 | SRBench 54 x 2 noise levels: 24 -> 42 of 108 (19 / 1); surrogate 34 -> 45 of 88 (11 / 0); no full fixed suites; the note mentions a VAL run that is not written up in it | n/r (not in the pushed `graph_eml.py`) | not merged |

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

One condition changed at a time (40 laws, 5% noise, N = 300; base 34/40): adding 1.5 x1 gives 11 (23 lost); SNR 2 gives 19; N = 50 gives 24; 7 distractors 32; SNR 10 35. So the gap to the fixed suite comes mostly from conditions, mainly the added linear term, not from overfitted constants. The split that isolates the linear term was chosen after seeing the data. This supersedes part 1's claim that Monod / Hill fail when constants are jittered.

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
