# Random-truth benchmark, part 2 (branch rand-bench-2)

v2 code: graph-v2 7f6ec0d (= fbadc8b plus the empty-greedy-path crash fix). The rows from part 1 (`results/rand_{rand,classic}.jsonl`) are from fbadc8b. All v2 numbers: domain rule, strict.
VAL not run. The holdout was not read: `bench_rand.py` used to load its manifest at import; that check is now off unless `HOLDOUT_CHECK=1`, so no overlap check was made for the new seed range 1e5-899,999.

## 1. Like for like
Harness differences, read off the code:

| | classic suite | rand_classic |
|---|---|---|
| criterion | `bench_unified.check`, 1e-6 on 2000 noiseless points of the box | the same call; no root count for laws |
| box | `BC.T` | the same |
| N | 300 | 50 / 200 / 1000 |
| noise | Normal, sd = 1% or 5% of rms f; as sd(f)/sd(noise): median 52 (1%), 10 (5%), range 1.8-20 at 5% | 9 families; sd(f)/sd(noise) = 2 / 5 / 10 / 50 (Gamma: shape 5) |
| p | the law's inputs (1-4) | + 0 / 2 / 7 distractors |
| truth | the law | + a linear term in one of its own inputs with probability .3 |
| constants | fixed | jittered |

**The jitter hardly tests the constants.** For 29 of the 40 laws it only changes scale and offset, which v2's free a + b root absorbs. Among them: Monod (K = 2 is an int <= 4, so it is never jittered), Hill n = 2 (K = 1) and Planck. The part-1 statement that these laws "fail once their constants are jittered" is wrong: their failures there cannot come from the constants.
**Planck and Haldane are not random-draw failures either.** On the fixed suite Planck is 0/6, Bateman 0/6, Haldane 1/6, relativistic 1/6.

Cells (`rand_like.py`, `rand_like_report.py`, rows `results/rand_like.jsonl`; same budget as part 1). "Only A / only B" = discordant pairs.

| comparison (A vs B, same draws) | n | A | B | only A | only B |
|---|---|---|---|---|---|
| classic conditions, original vs rand_classic jitter (a) | 78 | 67 | 65 | 3 | 1 |
| classic conditions, original vs every inner constant jittered, small ints too (b) | 78 | 61 | 55 | 7 | 1 |
| random conditions (well-specified draws), original vs jittered constants | 84 | 32 | 31 | 2 | 1 |
| .. SNR >= 10, N >= 200 | 32 | 20 | 20 | 0 | 0 |
| .. .. without the extra linear term | 23 | 18 | 18 | 0 | 0 |
| .. .. with it | 9 | 2 | 2 | 0 | 0 |

One condition changed at a time (original constants, 40 laws, 5% noise, N = 300, seed 0; base 34/40):

| change | recovered | lost | gained |
|---|---|---|---|
| + 1.5 x1 | 11 | 23 | 0 |
| sd(f)/sd(noise) = 2 | 19 | 15 | 0 |
| N = 50 | 24 | 10 | 0 |
| 7 distractors | 32 (1 timeout) | 3 | 1 |
| sd(f)/sd(noise) = 10 | 35 | 0 | 1 |

(a) Not a random sample of the suite: the run was cut short, and the rest of the queue kept only laws whose constants the jitter really changes. (b) 13 laws x 2 noise levels x 3 seeds, constants x exp(U(-.7, .7)). Losses: logistic 2, allometric 2 (at least one has exponent .99, close to a straight line), Haldane 1, competitive 1, Hill n = 3 1. Monod, Hill n = 2, Michaelis-Menten 18/18.

**Reading.**
- Overfitting to the constants is small: 61 -> 55 of 78 with every inner constant redrawn (7 lost, 1 gained; two-sided sign test p = .07). A small loss is not excluded.
- The 62% vs 88% gap comes from the conditions, mainly the added linear term. Without it the near-classic draws recover 18/23 = 78%, and the 5 misses are Planck, Haldane, Bateman (which also fail on the fixed suite) and 2 timeouts. This split was chosen after seeing the data; the +1.5 x1 cell (34 -> 11) confirms it on other data.
- This is still bad for v2: the fixed suite contains no law plus a linear term, and adding one costs two thirds of the recoveries. 88% describes isolated laws at N = 300 and low noise, nothing wider.
- Only constants and conditions were varied. The 40 laws themselves, and any tuning of the grammar and prior on them, are the same in every cell.

## 2. Why draws are missed
`rand_diag.py` -> `results/rand_diag.jsonl`: the 220 finished well-specified draws of part 1. The MAP is rebuilt from its key (every stored lp reproduced to .02) and the truth is scored under the same model, best of several encodings, all of which match the noiseless f to 1e-6. 36 of the 256 well-specified draws went over budget and are not classified.
criterion = right structure, rejected by the scorer | search = truth lp > MAP lp | prior = truth has the higher evidence, bits decide | likelihood = MAP evidence >= truth evidence.

| fam | n | ok | criterion | search | prior | likelihood | truth fits better (of prior + likelihood) | MAP = truth + spurious root |
|---|---|---|---|---|---|---|---|---|
| law | 106 | 45 | 0 | 20 | 23 | 18 | 27/41 | 0 |
| lin_odd | 15 | 2 | 0 | 1 | 8 | 4 | 12/12 | 0 |
| mult_log | 25 | 8 | 8 | 4 | 3 | 2 | 3/5 | 1 |
| periodic | 19 | 11 | 0 | 1 | 3 | 4 | 4/7 | 0 |
| rational | 28 | 3 | 0 | 0 | 7 | 18 | 22/25 | 0 |
| sparse_lin | 27 | 25 | 0 | 0 | 1 | 1 | 1/2 | 0 |
| all | 220 | 94 | 8 | 26 | 45 | 47 | 69/92 | 1 |
| Monod | 3 | 0 | 0 | 0 | 0 | 3 | 2/3 | 0 |
| Michaelis | 5 | 3 | 0 | 0 | 1 | 1 | 2/2 | 0 |
| Hill | 2 | 0 | 0 | 0 | 0 | 2 | 1/2 | 0 |
| Haldane | 3 | 0 | 0 | 1 | 1 | 1 | 1/2 | 0 |
| Planck | 4 | 0 | 0 | 1 | 3 | 0 | 3/3 | 0 |

- **Criterion misses are a scoring bug, not tolerance.** All 8 are mult_log: `c x2^2 x3^.5` counted as one term, but v2's log form `exp: ln(x2) + ln(x3)` has two roots, so it could never pass. Fixed in `bench_rand.py` (`nroots`). Corrected part-1 counts: mult_log 13 -> 24/66, sim_rand 86 -> 97/300, well-specified sim_rand 63 -> 71/172. rand_classic is unchanged (laws have no root count). No miss in any family is right structure with constants outside tolerance.
- **Search: 26 of the 118 real misses (22%)**, 20 of them classic laws. In 2 of the 26 the truth only wins from its true constants, i.e. the fixed starts fail.
- **Target: 92 of 118 (78%).** v2's own posterior prefers another formula, so more search cannot help. In 69 of the 92 the truth fits better, by a median of about 1 nat (law, rational) while costing 7-10 bits more. These data do not pay for the true formula under this prior.
- rational is the clearest case: 0 search misses, 25 target misses, 14 of the 25 already within 1% of f. A saturating term next to linear terms is replaced by a cheaper curve.
- Monod: 3 likelihood misses at N = 50 or SNR <= 10. Planck: 3 prior, 1 search. Haldane: one of each. Hill: 2 likelihood. Too few to say more.
- Added linear term (one_term cell, 29 misses): 5 search, 13 prior, 11 likelihood. SNR 2 (21 misses): 11 search. Low SNR also hurts the search, not only the evidence (`results/rand_like_diag.jsonl`).
- "Well-specified" follows part 1 and includes hetero1 and hetero|f|, which are not v2 noise families. One hetero1 miss is the truth's formula plus a spurious sin(cube(inv(cos(x1)))) root that wins by 34 nats of evidence: an overfit.
