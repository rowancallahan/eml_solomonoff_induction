# How often does the answer depend on the random seed?
Asked by the coordinating session on 25 December. **Description only: no mark, no change to any version, nothing follows for the default.** Written before any fit of these laws with this version and these seeds.

Why: grid-audit's corrected note on the laws 870,915 and 871,066: with seed 0 both are missed even without a limit, 5 and 27 nats worse than with the seed of the test.

## What is run
- **Version:** a331ec8 + main_next2.patch (synthesis 28a78f67) + time_C.patch (search-additive 060382d8): infer.py 5e8f56a09b370a60, model.py 7bf5d9371f612b32. The hosts build it and check it by hash.
- **60 laws, open sets only:** 30 of the 200 family sets 811,500-811,699 and 30 of the 200 graded laws at 1,800 rows (870,800-871,066, truths released in grid-audit f2c4d320). One fixed draw (`laws()` in seeds/seeds_drive.py, generator 20261225), no result looked at, no law exchanged. 870,915 and 871,066 did not come up. No sealed or reserved block.
- **"200-row family laws" is read as the block of 200 family sets.** Their rows are as drawn, 50 to 500.
- **Four fits per law, 240 in all:** seeds 0, 1 and 2 at the normal limit (120 reference seconds, of which the search gets 110.4), and seed 0 with three times that (331.2).
- 2 fits side by side, 1 thread, 8 GB each. The four fits of a law run one after the other in one slot, the order rotating, so the host's speed hits all alike. 10 parts of 6 laws. A part whose host drifts by over 20% runs again.

## What the seed changes
Only the random moves of the chains, in the first and the second round. The climbs, the scan and the choice of inputs are the same for every seed. **At the limit the clock also decides:** the same seed can stop at another place. So laws where a seed was cut are counted apart; on the others a difference comes from the seed alone. Cut = over 98% of the limit in all, or a peel that began with no time left or had a start that ended with at most .2 s left: with y > 0 each noise model has its own half, and one half can be cut while the total stays below (13 of 1,374 stored fits; the auditor's rule). **At 1,800 rows about 8 of 10 fits reach the limit** (329 of 400 in the last test), so there seed and clock are mixed for most laws; the seed alone can be judged almost only on the family half.

## What is reported (seeds/seeds_report.py; all 60, and each half)
- **(a) The equation differs** between the three seeds: by form (noise model and structure, constants left out), and as a function (two of them over 1% of the law's sd apart on 2,000 test points, root mean square). The second does not count two ways of writing the same thing.
- **(b) The log posterior** of the reported equations is over 1 nat apart. Also largest and median distance.
- **(c) Right answers:** each seed; the seed with the highest log posterior, chosen without the truth (tie: the lower seed); seed 0 with three times the limit. Compared: best of three against one seed, three times the limit against one seed, three times the limit against seed 0 (the same seed, so only the time differs), best of three against three times the limit. **The last is the one that counts for any later change of the method**; best of three against one seed only shows that more time was spent. "One seed" is the mean of the three, so that no lucky seed is the yardstick. The same for the squared error.
- Reference seconds used, because three seeds cost up to three times the time. A law that ends early costs less in both.

Grader: the audit's, as in the repair test; every answer by its equation, whatever its time. 80% intervals: Beta(1/2, 1/2) for shares, Bayesian bootstrap over laws for differences; if no law differs, that interval has no width and says nothing. A crashed fit is wrong, with error 1 and the lowest score, and is listed. Nothing is graded unless all 240 rows are there.

**Limits, known before:** 60 laws give wide intervals: a share of 20% has about +-7 points. Three seeds show less than all the spread there is. The long run has one seed only. Both halves were used in earlier tests of this search, so the level of right answers is no estimate for new laws; the comparisons between seeds are paired and less affected.

## Commands
In a checkout of the host's own branch that holds the frozen commit of synthesis (not the branch synthesis itself), one part per host, K = 0 .. 9:

    HOST=name bash seeds/seeds_run.sh seeds K

About 30 to 60 minutes per part, more on a slow or drifting host. The same command resumes. First, if wanted, `HOST=name bash seeds/seeds_run.sh dry 0` (12 short fits, about 7 minutes, pushes nothing). Rows go to results/seeds/seeds_K.jsonl on the host's branch; nobody opens them before all ten are in.

## Tried before the freeze
- Dry run: 12 fits, 3 sets outside the 60, two runs side by side; the seed reaches the chains (311, 305, 398 states scored on the family set).
- The ten parts hold each of the 60 laws once, and each version comes first 15 times.
- The report on 80 stored rows of the repair test under other names: the same grades as stored. These numbers say nothing about seeds.

## Read by the auditor (25 December), before any fit
Driver and runner: go, unchanged (67081fe2a1b0ddf7, dc69902d710d1b88); both blocks are open and the draw was repeated. The report was changed after that, before any row existed: the rule for "cut" and the comparison with seed 0, both asked for by the auditor.

# RESULT (25 December, report run once as fixed; rows hashed at 786e3b2f before it)
240 of 240 fits, none crashed; time-4, time-6, cfix-7, cfix-8. Longest fit 108% of its limit. results/seeds/report.txt, graded.jsonl. 80% intervals.

| | all 60 | family, 30 | 1,800 rows, 30 |
|---|---|---|---|
| (a) equation differs, form | 6 = 10% [6, 16] | 1 | 5 = 17% [10, 27] |
| (a) differs as a function | 3 = 5% [2, 10] | 1 | 2 = 7% [3, 15] |
| (b) log posterior over 1 nat apart | 6 = 10% [6, 16] | 1 | 5 = 17% [10, 27] |
| (c) right: seed 0 / 1 / 2 | 44 / 43 / 44 | 23 / 23 / 23 | 21 / 20 / 21 |
| best of three by log posterior | 44 | 23 | 21 |
| right in any of the three | 44 | 23 | 21 |
| seed 0 with 3 times the limit | **46** | 23 | **23** |
| reference seconds: three seeds / 3 times the limit | 203 / 138 | 96 / 37 | 310 / 239 |

| change in right answers, points | all 60 | 1,800 rows |
|---|---|---|
| best of three against one seed (mean) | +0.6 [+0.1, +1.3] | +1.1 [+0.1, +2.5] |
| 3 times the limit against one seed (mean) | +3.9 [+1.4, +7.0] | +7.8 [+2.8, +14.0] |
| 3 times the limit against seed 0 | +3.3 [+0.9, +6.4] | +6.7 [+1.8, +12.8] |
| **best of three against 3 times the limit** | **-3.3 [-6.4, -0.9]** | **-6.7 [-12.8, -1.8]** |

**Laws at the limit apart** (a seed was cut on 30, 5 of them family; right answers counted after the report):
| | equation differs | over 1 nat apart | right: seeds 0 / 1 / 2 | best of three | 3 times the limit |
|---|---|---|---|---|---|
| 30 laws, a seed cut | 5 | 5 | 21 / 20 / 21 | 21 | 23 |
| 30 laws, none cut | 1 | 1 | 23 / 23 / 23 | 23 | 23 |

## Reading
1. **The answer seldom depends on the seed.** Where the clock had no say, 1 of 30 laws gave another equation (870,919; wrong with every seed). Right or wrong changed with the seed on 1 of 60 (870,964).
2. **Best of three seeds finds nothing that seed 0 did not:** the same 44 laws. No law of the 60 is right with one of the other seeds only.
3. **More time helped more than more seeds, on two laws:** 870,821 and 870,937, both wrong with all three seeds, right with three times the limit, with far better scores (402 and 31 nats). No law was lost by the longer limit. It also cost less time than three seeds, because fits that finish stop early.
4. So these data give no reason to run several seeds. They do not show that the limit should be raised: that costs time and was not the question.

## Limits
- **Best of three seeds against 3 times the limit: -2.9 points [-6.8, -0.3] by posterior.rate, -3.3 [-6.4, -0.9] by the bootstrap over laws, and it rests on two laws.** Against seed 0: 0.0 [-1.7, +1.7] by posterior.rate. The bootstrap intervals in the table look surer than they are: they cannot contain 0 when every difference has the same sign. posterior.rate was computed after the report.
- The seed can matter a lot on single laws (870,821: 867 nats between two seeds, both wrong); 870,915 and 871,066, which started this, were chosen because they had changed. Here the laws were drawn blindly.
- At the limit seed and clock are mixed, so the 5 of 30 there are not the seed's alone.
- One long run per law, one seed. Laws used in earlier tests.

## Recounted by the auditor (25 December): report and graded rows identical
870,964, the only law where right or wrong changes with the seed: seed 1 has x1^2 exp(-.0004 x3) / x3 instead of x1^2 / x3, a superfluous factor with almost no effect, hence the same error and a lower score. It is overlong, not another law. So the seed never changed which law was found.
