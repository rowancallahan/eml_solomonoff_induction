# Search misses next to a linear term (branch `search-additive`)

Base: v2 = 7f6ec0d. Only proposals change; prior and evidence are untouched. All numbers: domain rule, strict.
A "search miss" = the truth scores higher than the returned MAP (`rand_diag.py`).

## Cause
On all 16 search misses of `fair_term` that I probed, the true root was **not in the proposal pool**. Two reasons:
1. The screen ranks library trees by their *marginal* correlation with the residual after one column. `x1 x2^2` is itself correlated with x1, so next to `b x1` it ranks 160-457 among the trees; by *partial* correlation it ranks 1.
2. Most other truths (`x1 x2/(x3 x4^2)`, `sqrt(x1^3/x2)`, `x1^2 sin(c x2)/x3`) are not in the shallow library at all. They are `x_j^a` times a tree that is.

## The change (graph_eml.py +17 / -2 lines)
- `factors`: score `x_j^a * T` and `T / x_j^a` (a = 1, 2, 3) for every library tree T, with an intercept and a linear term in **every** input projected out. The best 60 products join the pool. The slope of the linear term never has to be guessed. Cost: one matrix product per library chunk and factor.
- `library`: adds `exp(c * T)` with the usual rate grid for constant-free depth-1 trees T and squares of pairs (decays, normal densities). They are not class representatives, so the target is the same.
- The pool is fixed before the chains start, so every Hastings ratio is unchanged. `kernelcheck`, `mixcheck` (largest share difference .018) and `deepcheck` pass.

## Variants (fair_term, noise seed 0, 40 runs, development)
| variant | change | strict | gained | lost | time vs v2 | verdict |
|---|---|---|---|---|---|---|
| v2 | | 16 | | | 1 | |
| A | monomials x_i^a x_j^b x_k^c (-2..3, at most 3 inputs) in the pool, old screen | 17 | 1 | 0 | 1.42 | dropped: the screen discards most of them |
| A2 | A + a second screen by partial correlation (best pair with one of 50 columns) | 19 | 3 | 0 | 2.15 | dropped: slower, fewer gains than B |
| B | factor screen | 21 | 5 | 0 | 1.37 | kept |
| **B2** | B + `exp(c * T)` entries | **22** | **6** | **0** | 1.45 | **frozen** |
| C | B2 + monomials (A) | 22 | 6 | 0 | 1.38 | dropped: same runs recovered as B2, more code |

Idea B as briefed (fit the linear part, then exp-of-sum on the residual) was not built in that form: the slope fitted without the product is biased, and the log needs a positive residual. Projecting the linear terms out avoids both.
Times are the generating-noise fit; v2's times come from another machine, so the ratios are rough. The paired table below has same-machine times.

## Check: fair_term, all seeds (code frozen before seeds 1-2 were run)
| | n | v2 | new | gained | lost |
|---|---|---|---|---|---|
| seed 0 (development) | 40 | 16 | 22 | 6 | 0 |
| **seeds 1-2 (check)** | 80 | **31** | **44** | 13 | 0 |
| laws v2 recovers alone through the exp top | 44 | 10 | 21 | | |
| laws v2 recovers alone through the linear top | 58 | 37 | 44 | | |

| misses, all 120 runs | search | prior | likelihood |
|---|---|---|---|
| v2 | 32 | 9 | 32 |
| new | 11 | 16 | 27 |

- All 19 gains come from the search misses. Three former search misses are now prior misses: a better formula than v2's was found, and it is not the truth.
- **Seeds 1-2 are not fully held out.** Before the freeze I looked at why v2 misses them: pool membership and factor-screen ranks on runs 7, 17, 25, 44, 52, 67, and library membership on all of v2's search misses. The code was never run end to end on them first. 5 of the 13 gains are runs whose factor-screen rank I had seen; the other 8 (16, 26, 46, 47, 49, 53, 70, 100) are not.
- MAP lp: higher in 41 runs, lower in 5 (by 1.1 to 6.4 nats), none of the five recovered by v2. Planck seed 1 is one gain with a MAP 2 nats *below* v2's: luck, not better search.
- Search misses left: Gaussian 2 (the fixed starts miss the optimum), normal density 2, Planck 2, half-life 1, competitive inhibition 3, Bateman 1 (new).
- The variant was selected on the 40 classic laws with noise seed 0. Seeds 1-2 are the same laws, so this checks the noise, not new formulas. `new_forms` was not run.

## Common comparison draws (once; both arms on this machine, 4 in parallel, 300 s / 4.5 GB)
| | n | v2 | new | gained | lost | over budget v2 / new | median s v2 / new |
|---|---|---|---|---|---|---|---|
| sim_rand 1,000-1,109 | 110 | 48 | 49 | 2 | 1 | 25 / 25 | 14.3 / 17.6 |
| rand_classic 61,000-61,049 | 50 | 18 | 22 | 4 | 0 | 6 / 7 | 25.0 / 28.8 |
| all | 160 | 66 | 71 | 6 | 1 | 31 / 32 | |

- 6 vs 1 discordant: two-sided sign test p = .125. The gain on random draws is not established.
- Little to win: of the 89 finished well-specified draws v2 has 5 search misses, the new code 3.
- Seconds: the reported fit, draws both arms finished. v2 gives the same formula as the v2 rows of branch `search` on all 83 sim_rand draws finished in both.
- Lost: 1007 (`sin(c x21)` found as `cos(c + x21)`, .4 nats higher).
- Two Poisson-fit draws with negative-binomial noise at N = 50 end 17 and 32 nats lower (61035, 61027); both are misses in both arms.
- **Freeze broken once**: `factors` crashed on 1023 (p > 12, no input in the shallow model). A guard that acts only in that case was added and that draw rerun; it is a miss in both arms.

## No regression
| suite | n | v2 | new |
|---|---|---|---|
| sanity | 80 | 80 | 80 |
| odd | 16 | 15 | 15 |
| classic | 240 | 209 | 213 |

Classic: 6 gained (Planck 4, competitive inhibition 2), 2 lost (logistic 5% seed 0, where a wrong formula scores 3.7 nats higher; relativistic 1% seed 0, a search loss of .3 nats). **Two of the four Planck gains have a MAP 2-4 nats below v2's** (1% seed 1, 5% seed 1): v2 had found a better-scoring wrong formula that the new search misses. MAP lp higher in 43 runs, lower in 9. Median time 20.4 -> 25.2 s (v2 on another machine).

## Known gaps
- `x_j^a / T` is not among the products, so `(x1/(x2 x3))^2` is not built (seen on draw 1050 after the freeze; not tuned on).
- Only one power is multiplied on. The MAP often uses a slightly dearer encoding (`sqrt(x1/x2) x1` for `sqrt(x1^3/x2)`, about 1.5 nats).
- For p > 12 the screen only sees the inputs the shallow stage kept.

Rows: `results/search_additive_{variants,fair_term,fair_term_diag,common,common_v2,checks,sanity,odd,classic}.jsonl`. In `fair_term`, 37 of the 40 seed-0 rows are from B2 before it was shortened; the 3 rerun with the final code gave the same formula and lp.

# Combined version starts here
From this commit on, `search-additive` holds the combined version: factor screen (f438a70) + speed 0de6748 (deadline `budget=`, memory cap `max_gb=8`). The score of a graph is the same in all three. f438a70 is the factor screen alone; every number above is from it.
- No deadline: the same formula and lp as f438a70 on 4 of 4 fair_term runs (33, 45, 48, 105).
- `budget=60`, one noise model: an answer on 5 of 5 draws that had none before (sim_rand 1000, 1006, 1032, 1102, rand_classic 61008), in 60-67 s and at most 1.5 GB. None of the five is the true formula.
- `kernelcheck`, `mixcheck`, `deepcheck` pass without a deadline. `deepcheck` needed one stale cache call removed.
- Merged-mass line added in d0c08b9 (reporting only). Not done yet: 600 s, new_forms / classic / wide / poisson / sanity on the combined version, the linear part, the shorter screen, the ablation, the fresh draws.

## Split into model.py and infer.py
- `model.py` (116 lines): grammar, prior, likelihood. `Model(X, y, noise).score(top, trees)` is the log posterior of one graph, up to p(y). Plain NumPy / SciPy: no JAX, no NumPyro.
- `infer.py` (308 lines): the search. It scores graphs only through `Model.score`.
- `graph_eml.py` is an alias of `infer.py`, so the benchmarks run unchanged. The older NumPyro prototypes with these names are now `svi_model.py` and `svi_infer.py`.
- `check_split.py`: 306 graphs returned by real runs (three noises, both tops) score the same as before the split, difference 0. Two full fair_term runs (48, 105) give the same formula and lp.
- One rule that affects which graphs count is still in `infer.py` (`state`): a constant-free root equal, up to a + b *, to a cheaper library tree is not a state. It needs the library, so `model.score` alone does not apply it.

## Suites at 120 reference seconds: combined (d0c08b9) vs speed 0de6748
Same runs, same budget and runner (`grid_combined.py`, `grid_combined_report.py`). Errors relative to the training median, capped at 1.

| suite | n | recovered v2 / new | gained | lost | MSE in v2 / new | MAE in v2 / new | MSE ex v2 / new | MAE ex v2 / new | no answer | s |
|---|---|---|---|---|---|---|---|---|---|---|
| autofe | 21 | 18 / 18 | 0 | 0 | 0.0000 / 0.0000 | 0.0044 / 0.0045 | 0.0003 / 0.0003 | 0.0100 / 0.0097 | 0 / 0 | 22 / 19 |
| fair_term | 120 | 47 / 66 | 19 | 0 | 0.0006 / 0.0003 | 0.0163 / 0.0130 | 0.0433 / 0.0074 | 0.0797 / 0.0341 | 0 / 0 | 23 / 25 |
| linreg | 60 | 51 / 51 | 0 | 0 | 0.1001 / 0.1001 | 0.1223 / 0.1223 | 0.0959 / 0.0959 | 0.1360 / 0.1360 | 0 / 0 | 2 / 3 |
| odd | 16 | 15 / 15 | 0 | 0 | 0.0001 / 0.0001 | 0.0075 / 0.0076 | 0.0001 / 0.0001 | 0.0084 / 0.0073 | 0 / 0 | 38 / 28 |
| random | 102 | 49 / 54 | 5 | 0 | 0.0176 / 0.0102 | 0.0648 / 0.0568 | 0.0619 / 0.0704 | 0.1204 / 0.1257 | 0 / 0 | 19 / 21 |

nguyen (36 runs) is done here; no baseline rows yet.
- Recovered on these suites: 180 -> 204 of 319, 24 gained, 0 lost.
- random, extrapolation: MSE is slightly *worse* (.062 -> .070). Two draws (sim_rand 110, rand_classic 50016) move to a wrong formula with a higher score that blows up outside the range; one (sim_rand 98) improves.

| real, 28 sets | MSE in | MAE in | share > 1.1 x ridge MSE in | MSE ex | MAE ex | share > 1.1 x ridge MSE ex |
|---|---|---|---|---|---|---|
| combined | 0.376 | 0.552 | 0.04 | 0.442 | 0.571 | 0.21 |
| v2new | 0.390 | 0.565 | 0.04 | 0.515 | 0.628 | 0.29 |
| ridge | 0.508 | 0.692 | 0.00 | 0.540 | 0.664 | 0.00 |
| lasso | 0.513 | 0.703 | 0.04 | 0.539 | 0.663 | 0.00 |
| operon_bic | 0.411 | 0.564 | 0.18 | 0.548 | 0.636 | 0.32 |
| pysr | 0.508 | 0.677 | 0.50 | 0.490 | 0.619 | 0.36 |
| bms | 0.488 | 0.660 | 0.25 | 0.528 | 0.657 | 0.43 |

- Real sets: speed is the `v2new` rows of grid-mae, run on another host. Against speed, 9 sets are better and 2 worse in range, 8 and 4 in extrapolation. Most of the extrapolation gain is california, yacht and concrete.
- **The ridge floor is not met**: MSE more than 10% above ridge on 1 set in range and 6 in extrapolation (speed: 1 and 8). Worst: kin8nm .885 vs .309, no2 1.0 vs .583.
- **The package rows above were run on unscaled inputs** and are being rerun with scaled ones (grid-mae). Operon rerun, 27 sets, MSE in / extrapolation: Operon .363 / .479, combined .356 / .423, so nearly level in range. PySR and BMS at 120 s: not rerun yet, so the comparison with them is provisional.
- Nothing was run at 600 s: that waits for the version with the shorter screen and the linear part.

## Suites the combined version had not seen (120 s, d0c08b9 vs speed 0de6748)
| suite | n | recovered v2 / new | gained | lost | MSE in v2 / new | MAE in v2 / new | MSE ex v2 / new | MAE ex v2 / new | no answer | s |
|---|---|---|---|---|---|---|---|---|---|---|
| classic | 240 | 209 / 213 | 6 | 2 | 0.0043 / 0.0001 | 0.0110 / 0.0062 | 0.0071 / 0.0010 | 0.0209 / 0.0121 | 0 / 0 | 23 / 27 |
| new_forms | 210 | 163 / 169 | 9 | 3 | 0.0003 / 0.0003 | 0.0092 / 0.0083 | 0.0258 / 0.0311 | 0.0413 / 0.0433 | 0 / 0 | 16 / 22 |
| nguyen | 36 | 19 / 20 | 1 | 0 | 0.0005 / 0.0005 | 0.0191 / 0.0188 | 0.2052 / 0.1690 | 0.2732 / 0.2366 | 0 / 0 | 7 / 6 |
| poisson | 48 | 18 / 19 | 1 | 0 | 0.0932 / 0.0874 | 0.2341 / 0.2221 | 0.3132 / 0.2929 | 0.4151 / 0.3978 | 0 / 0 | 14 / 20 |

`wide` is run by another session. With the first table: 853 paired runs, recovered 589 -> 625, 41 gained, 5 lost.
- **new_forms** (not used to develop the screen): 9 gained (Shannon capacity 4, parallel resistors 3, one saturation law, two tones), 3 lost. Extrapolation MSE is slightly worse (.026 -> .031), all of it from the chirp `sin(c x^2)`: one run per noise level goes from 0 to 1.
- The 3 losses are search misses, 25 to 46 nats below speed's MAP: `sin(c x1 + c' x2)` twice, `sin(c x^2)` once.
- Chain seeds (`results/combined_chain_seeds.jsonl`; those 3 runs plus chirp 5% seed 1, 6 new chain seeds, one noise model): truth found in 3 of 24 runs by speed, 1 of 24 by combined. Both nearly always miss, so speed's original successes were largely luck. On chirp 5%, however, all six combined runs score below all six speed runs: there the larger pool seems to hurt. Not fixed.
- classic: the same 6 gained and 2 lost as without a deadline. Its MSE drop in range (.0043 -> .0001) is one run (centripetal 1% seed 0) where speed's formula is not finite.

## Finiteness condition (speed 3964542, merged in 7b21c70, selection only)
The answer, logZ and mass now use `Model.finite()`: the scored graphs that are finite on the whole box of the training inputs (`model.box`, interval arithmetic). The search and the score of a graph are unchanged.
- `check_split.py`: 306 graphs, difference 0. sanity: 80/80, every formula and lp identical.
- `check_finite.py`: `box` is sound on 6,878 random trees (4,328 accepted, all finite and inside their interval at 2,000 points). Of the 989 stored answers of the 120 s grid it rejects 5; those were rerun:

| run | exact before / after | before | after |
|---|---|---|---|
| centripetal 1% seed 0 | no / **yes** | truth + `inv(c + x2)`, a real pole | the truth |
| competitive inhibition 1% seeds 0, 2 | yes / yes | `x1/(c + c x1 + x2 + x1)` | same function, other encoding, same lp |
| Planck 1% seed 2 | no / no | truth + a root with a pole | truth + `exp(c (x1 + x2))` |
| BNG breastTumor (real) | - | `inv(c + x5)` | `sin(c x5)`, same error |

- classic seed 0 rerun: 80 runs, 72 -> 73 exact, only the three rejected answers above changed.
- **It can reject a correct formula.** The interval of `c x1 + x1` treats the two x1 as independent, so `x1/(c + c x1 + x2 + x1)` is rejected though its denominator has no zero in the box. Here an equal-scoring encoding was available both times; that is not guaranteed.
- Not checked: runs whose stored answer is accepted but whose noise model could change through logZ, outside classic seed 0 and sanity.
- The sampler still visits the wider space, so `mixcheck` tests that space. `deep_mass` (a search statistic) still counts all scored graphs.

# The regression move (f258d6a, branch synthesis) merged: c65240f
Lines: model.py 125 (unchanged by the merge; 116 without `box`), infer.py 474, bench_unified.py 99, graph_eml.py 2 (alias). The factor screen, the pair screen, the `exp(c * tree)` entries, the residual screen and the expansion checks are gone.
Conflicts decided: `finite` and `adopt` both kept in infer.py; bench_fast.py and deep_moves.py use the new `run(m, ...)` with `finite()`.
- check_split 306 graphs, difference 0. check_finite: same as before. kernelcheck, mixcheck, deepcheck, pathcheck, peelcheck pass. sanity 80/80, same formulas and lp as before the merge.
- 20 frozen draws (5 per group, `check_merge20.py`): 19 give the formula and lp of f258d6a. The other, 773018, is the finiteness rule at work (next section).
- `adopt` keeps the better of two optima: from the fixed starts of `Model.score`, and from the constants peel found. The formula and prior are the model's, but such a state can score higher than `Model.score` alone gives. In the 20 draws no answer did.

## The finiteness rule now rejects good equations
Checked on 390 answers of the frozen test (195 per version; keys cut at 400 characters left out). Real = a pole or a negative ln / sqrt argument found inside the box by sampling and minimisation.

| answers of | rejected | real | false alarm |
|---|---|---|---|
| 39e780c | 12 | 12 | 0 |
| f258d6a | 12 | 10 | **2** |

Both false alarms are nested sums, 2 of the 20 draws of that group: an input that appears twice is treated as two independent ones.

| draw | rule off: lp, MSE in / extrapolation | rule on |
|---|---|---|
| 773018 | -374.2, .00018 / .00001 | -461.0, .00020 / .00003, a much longer equation |
| 773003 | -308.4, .00088 / .0079 | -321.8, .0020 / .018 |

**Merged (`model.finite`, 8 lines):** where `box` fails, halve the box along one used input and test both halves. Accepted only if `box` proves every cell; at most 2,000 cells or 12 halvings per input, then rejected. The rule is unchanged (finite on the box of the training inputs); only its proof is sharper. model.py 133 lines, infer.py 474.
`check_finite.py`, extended (`results/check_finite.jsonl`):
- Poles exactly on a cell edge: 6,312 trees rejected, all; 37 trees with the pole outside the box accepted.
- Stored answers of the frozen test: 4 of 4 false alarms accepted, 22 of 22 real ones rejected. 366 were accepted before and still are.
- Second look at every accepted answer (dense random points plus poles found analytically): no violation, also on the 989 answers of the 120 s grid. Of those, 3 are rejected instead of 5; no exact one (before: 2).
- Time: at most 2.2 s for all scored graphs of a run (8 draws). In 773003 it accepts 545 of 553 graphs, before 246.
- The 20 frozen draws: 20 of 20 with the formula, lp and noise model of f258d6a (`results/check_merge20.jsonl`), 773018 included. sanity: 80/80, same formulas and lp.

## Grid driver (`grid_all.py`, not started)
Suites of `grid_combined.py` + SRBench at both noise levels + core_poly 720,108-720,215 + breadth (96 sets) + p = 1000 (20 sets, always 600 s), split over hosts by `k/n`, resumable. 1,321 jobs. Usage is in the file.
- Seeds >= 900,000 stop at an assert; the only exception is breadth's 960,000-960,199. The benchmark branches are pinned to commits, so every host has the same data code.
- Tested with 428519e: setup from nothing, one job of each suite (all finished), sharding and resuming. The p = 1000 job gives the lp and MSE of speed's f258d6a row, and its data match the stored checksums.
- Time on 7 hosts at host factor 1.5: 22 min at 17 s per run, 60 min at 49 s. 49 s is the mean of the first 13 test jobs; the median was 30 s. On the 11 that d0c08b9 also ran, this version took 1.6 times as long in total.

## Correct formulas the SRBench check rejects (check left as it is)
Clean data, R2 = 1, equal to the truth when the variables are positive (they are in the data; the check does not know it):
| problem | answer | truth | where |
|---|---|---|---|
| feynman_III_10_19 | `sqrt(Bx^2 m^2 + By^2 m^2 + Bz^2 m^2)` | `m sqrt(Bx^2 + By^2 + Bz^2)` | 428519e, 120 s. Passes when m stands outside the root (d0c08b9) |
| feynman_test_5 | `6.283 d^1.5 / (G^.5 (m1 + m2)^.5)` | `2 pi d^1.5 / sqrt(G (m1 + m2))` | d0c08b9, 120 s and 600 s |

Three d0c08b9 answers (III_10_19, I_30_3, shearflow2) fail the raw check only through constants like 1e-16 or powers like 1.0, and pass after float hygiene (`solved_clean`). The opposite error: feynman_test_1 passes wrongly (speed's notes, section 9d).

## Bug: states without their prior after the deadline (in f258d6a and every version since, up to 428519e; fixed)
Past the deadline `Model.state` returned a placeholder for an unscored graph with log prior 0, and `adopt` then cached a finite evidence with that 0. Such a graph scores too high by its whole prior (up to 83 nats seen) and can win the answer, logZ, mass and the choice of the noise model.
- Fix: the placeholder and `adopt` both use `lprior`. `fast` now asserts that every scored state carries its own prior, and `fit1` asserts it for the answer. All other places that build a `State` were read; they use `lprior`.
- `check_deadline.py` (`results/check_deadline.jsonl`): 16 runs with 5-25 s budgets on 428519e, 14 past the deadline. 6 had states without a prior (29-30 each), and in 3 of them it changed the answer. The 8 rerun on the fixed code, those 6 included: none, and every lp equals evidence + prior of a refit.
- Stored frozen-test answers of f258d6a: 196 of 200 could be rescored (the other keys were cut). 3 have an lp too high by about their prior: 770033 (counted right), 771046, 771059. 770059 and 771049 also score above a fresh fit, but not by their prior; undecided. An effect on logZ or on the noise choice cannot be seen from stored rows.
- The 20 draws used to check the merges had been chosen among runs that finished before the deadline, so they could not show this.
- Building the second-stage pool now looks at the clock (before: 9-20 s over with 10-20 s budgets on a loaded machine). Past the deadline the first pool stays in use. An unfinished pool is dropped, not kept: pools are shared between the noise models of a data set. All 16 runs of `check_deadline.py`: at most 1.0 s over, no state without its prior. infer.py 480 lines.
- On the fixed code, and again with the clock check: sanity 80/80 and the 20 draws 20/20, same formulas and lp as before; check_split 306 graphs, difference 0.

## Peel fix (e4542bd, branch synthesis) merged: cce899e, plus two clock checks
From synthesis: all three starting answers of a round are improved, not only the best; peel scores on up to 1,000 rows (before: 300); lognormal data get their own working response. Model unchanged.
- It made peel run up to 4.3 s past the deadline: `best` and `out` went on ranking candidates that could no longer be scored. Both now stop at the deadline; runs that finish in time are not affected. All 16 deadline runs: at most 2.7 s over, no state without its prior.
- sanity 80/80 same formulas and lp. kernelcheck, mixcheck, deepcheck, pathcheck, peelcheck, check_split, check_finite pass. (These and sanity ran without the clock checks, which only act past a deadline, and they have none.)
- The 20 draws: 18 the same formula; 773014 the same equation in another order, same lp; 773018 a better one, lp -374.2 -> -363.0.
- The removal of the 3-nat gate failed its test; the gate stays.

## Two reported equations per grid row (`icept.py`, `grid_all.py`)
`eq` = the answer without the intercept test (our column, fixed before the run); `eq_ic` = with it (rule of branch noise-intercept; side number, waits for the owner). Same fit, model and search untouched. Each has `.exact`, `.solved` (SRBench), errors, `.trees`, `.top` and `.v` (all digits); the equation text has 6 digits as in older grids.
- An equation whose intercept was dropped counts as exact only if the noiseless target has none. The older check refits a free intercept and would not notice.
- Against the 108 stored decisions of that branch on d0c08b9's SRBench answers: 105 equal. feynman_test_18: ours also starts at the constants found and gets a better refit. strogatz_shearflow1 (twice): the refit has a pole in the box and is refused by the finiteness rule; so would be the stored answer itself.
- SRBench: `exact` is now SRBench's own check, `solved_clean` the one after float hygiene.
- Tested on one job of 12 suites with 6aac3e1; the auditor's `newgrid.py` reads and grades the 8 rows it covers (breadth, core, bigp and real are left out there). `newgrid_breadth.py` needs all 96 rows, so it is not tested.

## Root fix of peel (arm E, b4f682a): tried and reverted
Peel's root regression was never empty, so that contexts could grow also when no single term pays. All correctness checks passed, but on the 20 frozen draws it was worse on two nested ones and better on none: 773014 (true structure lost, lp -2001.2 -> -2005.0) and 773018 (lp -363.0 -> -409.6; this draw uses its whole time budget and ran on a busy host, so that loss may be due to time). core-poly's fresh test then failed its mark (right 69 -> 65, allowed -2), so E is out by the rule. The paired test `ab_E.py` was stopped; its rows were not read. infer.py is that of 6aac3e1 again.

## Full grid final1 (6aac3e1, 22 Dec, 7 hosts and 2 spares)
1,321 jobs, each exactly once, `results/grid_final1_all_*.jsonl` (shard 1 was split: 1, 1b, 1c, 1d). Graded by the auditor (branch grid-audit). 1,319 rows ok, 2 not; both count as failures:
- srbench feynman_I_50_26 at 1%, timeout, **caused by the driver**: the fit ended in time (209 of 207 raw seconds when repeated), then the intercept test for `eq_ic` ran over 5 minutes on 22 free constants, before the row was printed. scipy's `max_nfev` does not count the calls for the Jacobian. Fixed after the grid: the fit's row is printed first; the test is bounded (60 s) and marked `eq_ic.cut`; it now takes 17 s there. The 108 stored decisions are unchanged.
- wide `I.6.2 normal(th; sig)`, rel, seed 1, LinAlgError in `Peel.entry`: the least squares over [other roots, new root] x weights. The new root, x2 / exp(..), reached 9e307: finite, but infinite after the weight (up to 140). d0c08b9 has no peel; f258d6a and 7c38c2b have the same line but finish this job. The weakness is as old as peel.

**`notes/peel_overflow.patch`, on 6aac3e1, not merged** (2 lines): stop at |column| >= 1e12, the bound with which `Model.fit` refuses a column anyway, and assert that the matrix is finite. The job then finishes with the equation 7c38c2b finds. sanity 80/80 same formulas and lp; the 20 draws the same lp and equation (773018 writes the free scale on another term); 16 deadline runs at most 2.4 s over, no wrong prior.

## Frozen version for the 360 new laws ("final2"), 22 December
**Code = commit a331ec8.** No later commit on this branch touches model.py, infer.py, graph_eml.py, bench_unified.py or bench_suites.py.

What is new since final1 (6aac3e1):
- **Overflow fix (42db355):** `Peel.entry` overflowed on wide I.6.2 rel, seed 1 (crash in final1).
- **linear_only (8060abb):** option, off by default; with it off, 10 data sets are bit-identical.
- **Finiteness proof with a clock check (f4e696f):** final1 overran on N28 Breit-Wigner (124 and 136 s) because the proof ran over all scored states after the search, up to 2,000 cells each. It now takes the best states first; after the deadline each tree gets 100 cells and the check stops at the first proven state. Runs in time are unchanged. Cost in late runs: N28 seed 2 at 90 s gives lp 639.5 where the full proof gives 648.2.
- **Intercept test in the model (a331ec8, approved by the owner):** `Model.icept`, on the reported equation only, inside the budget; out of time = the intercept stays. Normal noise and lognormal noise (on log y); not Poisson, exp output or linear_only. Decisions as icept.py on 108 of 108 stored SRBench answers.

Checks on a331ec8: sanity 80/80 and 20 draws as before; 16 deadline runs at most 3.0 s over and the N28 runs at most 3.2 s over (whole fit, raw seconds), no wrong prior; check_linear_only, check_split, check_finite, kernelcheck, peelcheck pass; search bit-identical on 10 data sets.

Identity check (`check_final2.py`, every 22nd final1 job without breadth, 56 jobs, host factor 1.34): **54 of 56 identical**, search answer and reported equation (against eq_ic of final1). The two others stop at the deadline and differ by host speed, not by code:

| job | final1 | here | final1's code here, same budget | new code, final1 host's raw budget |
|---|---|---|---|---|
| core 720155, lp | -306.10 | -312.19 | -312.19 | -306.10 |
| srbench feynman_test_15@0.01, lp | 1013.52 | 963.33 | 1007.07 | 1013.52 |

test_15 also varies between runs on one host (963 in the check; 1007 in three later runs, two at budgets .03 and .14 s shorter): its score still climbs when time ends (normal fit alone: 905 at 60 s, 914 at 68 s, 954 at 72 s). The shortened proof lost nothing in those runs (all 99 states proven either way).
So the reference-second budget does not make hosts equal for runs that hit the deadline.

Driver bug in final1: `secs` of the core rows included the intercept test (720193: 191.8 stored, 111.7 for the fits; 720189: 115.1 and 113.1). Right time = sum of fits[*].secs_raw / host_factor. Fixed in a331ec8.
