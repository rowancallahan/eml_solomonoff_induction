# Random-truth benchmark, part 2 (branch rand-bench-2)

v2 code: graph-v2 7f6ec0d (= fbadc8b plus the empty-greedy-path crash fix). The rows from part 1 (`results/rand_{rand,classic}.jsonl`) are from fbadc8b. All v2 numbers: domain rule, strict.
VAL not run. The holdout was not read: `bench_rand.py` used to load its manifest at import; that check is now off unless `HOLDOUT_CHECK=1`, so names and truths of new draws are not compared with it. Seeds cannot collide: the parent session gives the holdout seeds as 900,000-900,061, outside both the DEV and the VAL ranges.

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
| lognormal noise, 5% (38 laws with f > 0, base 32/38) | 34 of 38 | 0 | 2 |
| Poisson noise, mean count 400 (same 38 laws) | 31 of 38 | 2 | 1 |

(a) Not a random sample of the suite: the run was cut short, and the rest of the queue kept only laws whose constants the jitter really changes. (b) 13 laws x 2 noise levels x 3 seeds, constants x exp(U(-.7, .7)). Losses: logistic 2, allometric 2 (both with exponent .99, almost a straight line), Haldane 1, competitive 1, Hill n = 3 1. Monod, Hill n = 2, Michaelis-Menten 18/18.

**Reading.**
- Overfitting to the constants is small but probably real: with every inner constant redrawn, -7.7 points, 90% interval [-14, -3] resampling the 13 laws (61 -> 55 of 78; sign test over runs p = .07). With the rand_classic jitter: -2.6 [-8, 2] under classic conditions, -1.2 [-6, 3] under random conditions.
- The 62% vs 88% gap comes from the conditions, mainly the added linear term. Without it the near-classic draws recover 18/23 = 78%, and the 5 misses are Planck, Haldane, Bateman (which also fail on the fixed suite) and 2 timeouts. This split was chosen after seeing the data; the +1.5 x1 cell (34 -> 11) confirms it on other data.
- **Correction: the +1.5 x1 cell overstates the loss.** The noise there is 5% of the total, so it often buries the law. Where the part of the law that a linear fit cannot explain is below the noise sd (20 laws), recovery goes 15 -> 1; where it is above (20 laws), 19 -> 10. Section 1c is the fair version.
- 88% describes isolated laws at N = 300 and low noise, nothing wider.
- Only constants and conditions were varied. The 40 laws themselves, and any tuning of the grammar and prior on them, are the same in every cell.

90% intervals of the one-at-a-time differences in points, resampling laws: + 1.5 x1 -58 [-70, -45], SNR 2 -38 [-50, -25], N = 50 -25 [-38, -15], distractors -5 [-13, 3], SNR 10 +3 [0, 8], lognormal +5 [0, 11], Poisson -3 [-11, 5]. Noise type does not matter here as long as v2 is told the right family.

## 1b. New function forms, classic conditions
The direct overfitting test. `new_forms.py`: 35 forms not in the classic list, committed (e9f604a) before any run. 40 were written; the parent session compared them with the holdout formulas and dropped 5 (one matches in form, four share a name). Their rows are removed; they remain in the git history. That check was not exhaustive, so for the 35: no known overlap. Same conditions as the suite (N = 300, 1% and 5% noise, 3 seeds, no distractors). Inputs 12 / 11 / 10 / 2 forms with 1 / 2 / 3 / 4 (classic 15 / 13 / 10 / 2). Truth bits: mean 23.9, median 22.4 (classic 24.1, 23.9). The forms were chosen by the same agent that ran the test, who knew v2's node types, and all are written in those node types: this tests new combinations of known operators, not functions outside the grammar.
Cheapest encoding, classic vs new: exp top 9/40 vs 6/35; two roots 6/40 vs 11/35. The new list has fewer exp tops and more sums, so equal mean bits hide a somewhat different mix.

| | classic list | new forms |
|---|---|---|
| all | 209/240 | 163/210 |
| per form, 95% bootstrap over forms | 87% [78%, 95%] | 78% [66%, 89%] |
| 1% noise | 107/120 | 85/105 |
| 5% noise | 102/120 | 78/105 |
| 1 inputs | 75/90 | 49/72 |
| 2 inputs | 69/78 | 53/66 |
| 3 inputs | 53/60 | 49/60 |
| 4 inputs | 12/12 | 12/12 |
| truth bits 0-15 | 54/54 | 35/36 |
| truth bits 15-20 | 35/36 | 43/54 |
| truth bits 20-25 | 44/48 | 33/36 |
| truth bits 25-30 | 32/42 | 27/36 |
| truth bits 30-50 | 44/60 | 25/48 |

new forms not 6/6: {'N02 braking distance': '5/6', 'N09 hyperbola': '0/6', 'N12 chirp': '1/6', 'N13 softplus': '3/6', 'N14 Lennard-Jones 12-6': '0/6', 'N15 two tones': '4/6', 'N25 parallel resistors': '3/6', 'N27 travelling wave': '2/6', 'N28 Breit-Wigner': '0/6', 'N35 Vmax S/(K + S)': '5/6', 'N36 norm in 3D': '0/6', 'N37 Shannon capacity': '2/6'}
classic not 6/6: {'kinetic m v^2/': '5/6', 'relativistic m': '1/6', 'centripetal m ': '4/6', 'Planck nu^3/(e': '0/6', 'Hill n=3 S^3/(': '4/6', 'logistic 10/(1': '4/6', 'competitive in': '4/6', 'Haldane 2 S/(0': '1/6', 'Bateman 5(exp(': '0/6'}
permutation test over forms: p = 0.235

| list | n | ok | criterion | search | prior | likelihood |
|---|---|---|---|---|---|---|
| classic | 240 | 209 | 0 | 7 | 16 | 8 |
| new forms | 210 | 163 | 1 | 35 | 10 | 1 |

- New forms: 78% vs 87%. Difference -9.5 points, 90% interval [-22, 3], resampling forms; permutation p = .24. Not significant, and a drop of 20 points is not excluded.
- **The kind of miss changes: search misses go from 7/240 to 35/210** (3 vs 9 forms affected, permutation test over forms p = 0.018; this comparison was made after seeing the table). On the new forms the truth has the higher posterior in three quarters of the misses and v2 does not find it. That fits a search (moves, starts, pool, stopping rule) tuned on the classic list; prior and likelihood misses do not grow.
- Lost completely (0/6): Breit-Wigner, 3D norm, Lennard-Jones (nearly all search) and hyperbola (a cheaper curve fits). Mostly lost: chirp 1/6, travelling wave 2/6, both search by 13-70 nats.

## 1c. Fair added term
law + b x1 with sd(b x1) = sd(law), noise sd = 5% of the law's own rms, 40 laws x 3 seeds. "Without" = the suite's own 5% rows (same x and noise draws). `results/rand_like.jsonl` (cell fair_term), `results/fair_term_diag.jsonl`, 7f6ec0d, no run over budget. This cell is now development data for the search runner (seed 0 tuned, 1-2 checked), so later results on it are not unseen.

| | n | without the term | with it | search | prior | likelihood |
|---|---|---|---|---|---|---|
| all | 120 | 102 | 47 | 32 | 9 | 32 |
| nonlinear part of the law / noise sd < 1 | 12 | 12 | 1 | 2 | 2 | 7 |
| 1-3 | 36 | 29 | 11 | 8 | 5 | 12 |
| >= 3 | 72 | 61 | 35 | 22 | 2 | 13 |

| MAP without the term (102 recovered runs) | n | still recovered with it | search | prior | likelihood |
|---|---|---|---|---|---|
| exp top (one product / exponential of everything) | 44 | 10 | 20 | 1 | 13 |
| linear top | 58 | 37 | 7 | 5 | 9 |

- **The exp top is what breaks.** v2 finds products and exponentials cheaply as `exp(sum of roots)`; once a linear term is added that top no longer applies and the law must be one nested root. Those laws fall 44 -> 10, the others 58 -> 37. (Split chosen after the run.)
- 55 runs lost, 0 gained: -46 points, 90% interval [-57, -35] resampling laws. The unfair cell exaggerated the loss (34 -> 11 of 40), but the fair one still loses more than half, and still loses 26 of 61 where the law stands well clear of the noise.
- 32 of the 73 misses are search misses: the truth scores higher and is not found (Kepler, half-life, the normal density and projectile fail this way on 3/3 seeds).
- The prior and likelihood misses are mostly smooth one-input curves (Monod, Michaelis-Menten, Hill n = 2, Gompertz, Arrhenius, Q10, allometric, all 3/3 -> 0/3): next to a free linear term, a cheaper curve fits as well.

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
- **Target: 92 of 118 (78%).** v2's own posterior prefers another formula, so more search cannot help. In 69 of the 92 the truth fits better, by a median of 1.7 nats, but costs a median of 9.6 bits more. These data do not pay for the true formula under this prior.
- rational is the clearest case: 0 search misses, 25 target misses, 14 of the 25 already within 1% of f. A saturating term next to linear terms is replaced by a cheaper curve.
- Monod: 3 likelihood misses at N = 50 or SNR <= 10. Planck: 3 prior, 1 search. Haldane: one of each. Hill: 2 likelihood. Too few to say more.
- Added linear term (one_term cell, 29 misses): 5 search, 13 prior, 11 likelihood. SNR 2 (21 misses): 11 search. Low SNR also hurts the search, not only the evidence (`results/rand_like_diag.jsonl`).
- "Well-specified" follows part 1 and includes hetero1 and hetero|f|, which are not v2 noise families. One hetero1 miss is the truth's formula plus a spurious sin(cube(inv(cos(x1)))) root that wins by 34 nats of evidence: an overfit.

## 3. Baselines
PySR 2.7.3 (+ - * / exp log sqrt square sin cos, maxsize 30, serial, squared error, `model_selection = best`), Operon (pyoperon, same operators, length <= 30, MDL selection), 60 s wall per draw, one thread, 4 runs at a time on this container (4 cores). `rand_base.py`; the scorer applies v2's criterion to the refitted formula (truths with perturbed constants pass it). v2 is told the noise family; PySR and Operon are not.

### Cells, noise seed 0
| cell (noise seed 0) | n | v2 strict | v2 within 60 s | PySR 60 s strict | PySR any front member | v2 only / PySR only |
|---|---|---|---|---|---|---|
| classic | 80 | 71 | 50 (median 43 s, p90 91 s) | 54 | 59 | 19 / 2 |
| new_forms | 70 | 56 | 56 (median 21 s, p90 47 s) | 47 | 50 | 14 / 5 |
| fair_term | 40 | 16 | 15 (median 32 s, p90 72 s) | 17 | 17 | 3 / 4 |

- **New forms are not harder in general.** PySR: 54/80 = 68% on the classic list, 47/70 = 67% on the new forms. v2: 89% -> 80%. So v2's lead over PySR falls from 21 to 13 points off its own list. The change in the lead is -8 points, 90% interval [-24, 7] resampling forms: compatible with no home advantage at all.
- **With the fair added term v2's lead is gone: 16 vs 17 of 40.** On the same laws at 5% noise without the term, v2 has 34 and PySR 24. v2 loses 18, PySR 7. The difference between the two losses is 28 points, 90% interval [10, 45] resampling laws. The term makes the problem harder for both, but most of v2's loss is its own weakness.
- v2's classic rows have no wall time and come from another machine, so its 60 s count there is approximate.

### 102 random draws (17 per function family, well-specified noise)
Two readings, side by side. v2 rows are part 1 (fbadc8b, other container, cap 300 s, some times inflated):

| fam | n | v2 | v2 <= 60 s | pysr | operon |
|---|---|---|---|---|---|
| law | 17 | 8 / 11 | 4 / 5 | 7 / 8 | 4 / 7 |
| lin_odd | 17 | 0 / 2 | 0 / 2 | 1 / 2 | 4 / 7 |
| mult_log | 17 | 9 / 9 | 4 / 4 | 12 / 13 | 5 / 8 |
| periodic | 17 | 9 / 11 | 8 / 10 | 4 / 9 | 5 / 8 |
| rational | 17 | 1 / 8 | 0 / 4 | 0 / 8 | 0 / 2 |
| sparse_lin | 17 | 15 / 15 | 12 / 12 | 9 / 12 | 10 / 13 |
| all | 102 | 42 / 56 | 28 / 37 | 33 / 52 | 28 / 45 |

- **Correction (measured times).** The "v2 <= 60 s" column above (28) is wrong: it comes from part-1 times, many of them inflated by oversubscribed CPUs, with the second noise fit guessed. All 102 draws rerun at 7f6ec0d with wall time, 4 at a time on this container like PySR (`results/rand_102_7f6ec0d.jsonl`): **39 within 60 s, 40 within 120 s, 42 within 300 s**. The strict outcome is the same as fbadc8b on all 102.
- At equal 60 s: v2 39, PySR 33 (15 only v2, 9 only PySR, p = 0.31). v2 is ahead but not significantly, so still no established win on random equations.
- 18 of the 102 never finish: 15 hit the 4.5 GB cap, 3 the 300 s cap.
- The truth is somewhere on PySR's Pareto front in 53 of 102, more than v2 finds at all; its default selection picks it in 33. (Front membership uses the truth, so it is an upper bound, not a method.)
- Operon 28/102 (21 only v2, 7 only Operon, p = .01).
- BMS: stopped at 40 of 102 draws, no result reported. PySR at 300 s: not run. Both moved to the grid runners (120 s).

## 4. Seed ranges
`bench_rand.py` accepts DEV seeds 0-899,999. With `--val` it accepts exactly sim_rand 901,000-901,199 and rand_classic 902,000-902,099, and nothing else. `check_rand.py` tests the assert on the boundary seeds without generating a draw. No VAL draw was generated.

## 5. The two crashed rows, rerun at 7f6ec0d
`results/rand_rerun_7f6ec0d.jsonl`, same budget. Neither is a recovery, so the part-1 counts do not change.
- sim_rand 156 (Poisson, SNR 2, N = 200, p = 50): finishes in 9 s; MAP = the truth ln(x19) plus a spurious x19 root. Not strict.
- sim_rand 215 (Poisson, SNR 10, N = 1000, p = 100): no crash any more, but MemoryError at the 4.5 GB cap. So 41 of the 42 exit1 rows are out-of-memory at 7f6ec0d.

## 6. v2 at grid budgets (7f6ec0d)
`results/grid_v2_*.jsonl`. Strict recoveries by measured wall time.

| suite | n | exact 60 s | 120 s | 300 s | median / p90 s | out of memory | timeout |
|---|---|---|---|---|---|---|---|
| new_forms | 210 | 161 | 163 | 163 | 20 / 53 | 0 | 0 |
| fair_term | 120 | 42 | 47 | 47 | 30 / 62 | 0 | 0 |
| random | 102 | 39 | 40 | 42 | 18 / 300 | 15 | 3 |
| autofe | 21 | 13 | 16 | 18 | 20 / 93 | 0 | 0 |
| odd | 16 | 10 | 11 | 15 | 43 / 152 | 0 | 0 |
| nguyen | 36 | 19 | 19 | 19 | 7 / 20 | 0 | 0 |

classic, wide, linreg and poisson run on other branches (grid-v2-classic, grid-v2-wide). For odd and autofe the outcome is the same as in the stored fbadc8b rows on every run. **Odd depends on the budget: 15/16 at 300 s, 11/16 at 120 s.**

**Times.** random, new_forms and fair_term ran on the first host, like the PySR and Operon rows of section 3. After a container restart the host was about 3x slower: four fair_term runs repeated, same posterior values, 20-35 s -> 61-112 s; numpy and scipy unchanged. For the other suites `grid_v2.py` repeats those four runs before each suite, scales the 300 s cap by the median ratio and reports first-host seconds (`secs`), with `secs_raw` and `host_factor` in each row. The four ratios spread by about +-10%, so a count at exactly 60 or 120 s carries that uncertainty. For random, new_forms and fair_term `secs` includes about 2 s of start-up.

**nguyen: 19/36, but only 10 are the true formula** (nguyen8, 9, 11 on 3/3 seeds, nguyen10 on 1/3). The paper criterion is a max error below 1% on the training range without a structure check; nguyen1, 5 and 12 pass with a wrong formula such as `exp(x) + sin(x) + x` for x^3 + x^2 + x.
