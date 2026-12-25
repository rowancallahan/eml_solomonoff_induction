# Final stage: a sampler after the search. BOTH SAMPLERS FAILED THEIR MARKS, not in the package

**Metropolis-Hastings (final_stage.py): failed in three tries. Tempered SMC (smc.py): failed in its one try. Both failed on precision in the hardest of three toy cases (exp top); neither was run on real or family data.
So the package may claim a "share among the equations found", not a probability.** No rerun with more particles, no further samplers (coordinator, 23 December).

## Metropolis-Hastings

`final_stage.py`: Metropolis-Hastings on the exact target; 90% the moves of infer.py, 10% draws of whole roots from the prior. `final_stage_check.py`: the test. Logs: results/final_stage/. Marks were fixed before the first run.

| run | steps per case | largest abs(z) of the 12 best (mark 4) | total variation (mark .03) | |
|---|---|---|---|---|
| evidence off, prior move alone | 480,000 | 1.5 | .006 | pass |
| try 1: weak / present / exp top | 80,000 | 2.2 / 2.0 / never visited two graphs | .016 / .039 / .056 | fail |
| try 2, `eml(x_i, x_j)` allowed | 320,000 | 2.2 / 2.8 / 1.7 | .005 / .028 / .039 | fail (exp top) |
| try 3, exp top only, other seed | 960,000 | 3.0 | .0311 | fail |

- Try 3: the exact scores are those of the package in all 360 graphs visited. Noise between the 16 chains alone gives a total variation of .011-.031 (5-95%). So .0311 is at the edge of noise; a small bias is not excluded.
- **Missing mass** (share of visits to graphs that search never scored): weak .01; present .28; exp top .38 / .57 / .63 in the three tries. Within try 3 the chains range from .41 to .84. Much is missing; how much is not known to better than about .1.
- **The best equation** did not change in the exp case (no better score among 81,064 graphs). Its share did: .74 when the search's states are renormalised, **.27 (error .02)** in the final stage.
- Only toy cases (2 inputs, 30 rows). Nothing was run on family sets: marks B-E are open.

## Wording, whatever comes out of SMC
**For the docs:** "The percentage beside an equation is its share among the equations the search found: exact scores, divided by their sum. It is not the probability of the equation. Equations that were not found are left out, so the true probability is lower, and by how much is not known. We tried to estimate it with two samplers and offer neither: with 10 inputs the total of one was at least 1.7 times too low while its 8 runs agreed to within about a quarter."
**For the output (proposal, for the next version; frozen files untouched):** column `share of found` instead of `mass` or `probability`, and under the table: "Shares among the N equations found; equations not found are not counted."

# Plan: tempered SMC from the prior

**Why.** The weak point above is the missing mass: a ratio of visits from chains that mix slowly. SMC estimates the total Z directly, so missing mass = 1 - (sum of exp(lp) over the graphs search found) / Z, and it needs no visit to any particular graph.

**Algorithm**, about 25 lines on top of final_stage.py:
1. M particles from the prior: K geometric, top 4/5 : 1/5, roots from `draw`; first weights = prior of model.py / probability of the draw (pointers, repeated trees and order make them differ). Draws above 60 nodes are drawn again: the target is the prior cut at that size.
2. Target t: prior x evidence^b, b from 0 to 1. The next b is chosen so that the effective sample size stays at 90%.
3. Reweight, add the log of the mean weight to log Z, resample (systematic).
4. n steps of the moves of `final_stage.py` at this b for every particle, with their exact ratios. `Chain.mh` has the temperature already.
5. Output: weighted particles, log Z; any equation, found or not, has probability exp(lp) / Z.

**Differences from arXiv:2512.10849:** its prior over equations is uniform, ours is 2^-bits; its moves are asymmetric and not corrected, ours carry the proposal ratio. As there, the b steps are adaptive, so Z is consistent but not exactly unbiased; a second run with the b steps of the first one fixed removes that.
**Search's results may enter only through the pool of the moves**, never as particles: that would bias Z.

**Marks, fixed on 23 December before the first run on a marked case** (smc.py, smc_check.py; size chosen on a separate case, `tune`; 1,500 particles, 3 steps per temperature, 8 independent runs, one attempt, at most 10 minutes per case and space). All must hold in all three cases:
- 1a, only the enumerated graphs allowed: mean Z within 10% of the exact sum; relative standard deviation of Z of one run at most .2; the 12 best shares within 7.3 errors (error between runs; t test with 7 degrees of freedom, 1% over all 72 shares: with 8 runs, 4 errors would fail a correct sampler in about 3 of 10 tests); total variation at most .03.
- 1b, all graphs: relative standard deviation of Z at most .2; share of the enumerated graphs by exact sum / Z and by particles at most .05 apart; the 12 best within 7.3 errors; total variation among the enumerated at most .03.
- Step 2, only after 1 passes and the coordinator says so: 20 family sets, is Z stable at all?  Marks B-E above.
- If 1 fails: no more samplers; the wording above stays.

**Result (one attempt): step 1 FAILED, on the exp top over all graphs. No more samplers; the wording above stays.** Logs: results/final_stage/smc_*.log.

| case | space | mean Z / exact sum | spread of one run (.2) | total variation (.03) | largest abs(z) (7.3; old limit 4) | enumerated share, by Z / by particles (.05) | seconds, 8 runs (600) |
|---|---|---|---|---|---|---|---|
| present | enumerated | .968 | .09 | .025 | 2.1 | | 365 |
| present | all | | .16 | .029 | 4.1, above the old limit | .838 / .827 | 447 |
| weak | enumerated | .998 | .03 | .009 | 2.3 | | 54 |
| weak | all | | .03 | .010 | 1.4 | .993 / .990 | 34 |
| exp top | enumerated | .996 | .13 | .028 | 1.2 | | **619** |
| exp top | all | | **.33** | **.042** | 1.5 | .553 / .552 | **1021** |

- Z is right wherever it can be checked: within 4% of the exact sum in all three cases. What fails is the precision over all graphs in the hardest case, at this number of particles; the time limit is broken there as well.
- Missing mass, SMC / Metropolis run: present .26 / .28; weak .01 / .01; exp top .57 / .63 (last try). Two different methods agree that much is missing.
- Best equation, share of found -> exp(lp) / Z: present .54 -> .39; weak .77 -> .76; exp top .74 -> .32 (Metropolis: .27).

**Cost and growth (unmarked; results/final_stage/smc_growth.py, .log; 60 rows, only x1 and x2 matter, 500 particles, 8 runs, all graphs)**

| law | inputs | search: s, scored, ms each | SMC, one run: s, new graphs, ms each | spread of Z | particles for spread .2 | sum of the found / mean Z |
|---|---|---|---|---|---|---|
| ln(x1) + x2 | 2 | 2.4, 47, 51 | 36, 1795, 20 | .19 | 460 | .67 |
| | 5 | 7.3, 98, 74 | 26, 1291, 20 | .08 | 80 | .82 |
| | 10 | 11.1, 116, 96 | 30, 1775, 17 | .46 | 2,600 | .81 |
| exp(x1 - x2^2) | 2 | 29.0, 512, 57 | 53, 2421, 22 | .33 | 1,300 | .97 |
| | 5 | 45.3, 709, 64 | 52, 2530, 21 | .42 | 2,200 | 1.04 |
| | 10 | 41.7, 1075, 39 | 40, 2349, 17 | .23 | 660 | **1.72** |

- **The spread between runs does not warn.** The sum of the found can't exceed Z, yet it is 1.72 times the mean Z with 10 inputs (all found graphs but one of no weight are states for SMC too: checked). So Z was too low by a factor of at least 1.72 on average, while the spread was a harmless .23. The column "particles for spread .2" (500 x (spread / .2)^2) is therefore at best a lower bound; no growth law can be read from it.
- One of the 8 runs with 10 inputs on the first law gave a Z lower by exp(-17), and still ended with search's best equation among its particles.
- A usable check in one direction only: Z below the sum of the found proves a failed run; Z above it proves nothing.

**Cost.** One step took 2.3 ms here with 2 inputs. 120 reference seconds are about 80,000 steps: M = 400, 40 temperatures, 5 steps. Family sets with hundreds of inputs will be slower per step; not measured.
**Main risk.** With hundreds of inputs and 8 or more terms almost no prior particle is near the answer. Everything then depends on the moves at middle temperatures; if they are too few, Z comes out too LOW, and the missing mass too low or even negative, without a warning except the spread between runs. That is what mark B is for.
