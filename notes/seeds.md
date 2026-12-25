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
