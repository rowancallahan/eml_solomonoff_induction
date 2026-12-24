# Repair of the starts of peel, and its test
**Committed before any fit of the test.** Cause: notes/lorentz_trace.md. Patch: notes/start_fix.patch on main-next (a331ec8 + main_next.patch of synthesis 2795a7fc).

## The repair
One line of `peel`. Before: starts = [better of (chains' state, scan's sum), 3 pilots]. Now: [chains' state, 3 pilots, scan's sum]. No new number, prior and evidence untouched, the moves of the chains untouched (kernelcheck passes). infer.py 68fd970a2eeea0b2, model.py 7bf5d9371f612b32 (as main-next).
- The scan is still **computed** first, before the pilots, so that nothing else changes; only its improvement comes last. At 1,800 rows computing it took 36 s of 200.
- One start more is improved, so fits get slower where time is left. Where time is short the scan's sum may get none: then the gain of the scan is lost there. The table of starts shows both.
- Left alone: the starts have no share of the time. How often the first start alone uses the limit is counted.
- **Not cured by this repair:** computing the scan comes before every start. In the dry run (VaSST sim1, 1,800 rows, 20 s limit) it took 6 - 15 s, and in the new versions often no start was begun in time. With y > 0 there are two noise models, so each has about 55 s at the limit of 120. Counted apart: "no start begun in time".
- Seen before the test, on the set of the diagnosis only (FCE/0.0/2): law at 48 s of 200.

## Data, all open (diag/start_data.py, data_start/)
| block | sets | versions | limit, reference s |
|---|---|---|---|
| n1800 | 200 laws of 850,000-850,359 drawn again at 1,800 rows: same law, slope and noise sd, new inputs and noise (rng [seed, 20261222, 1800]); lowest seeds from 850,012 on, 140 with 3-4 inputs, 60 with 1-2 | a331ec8, main-next, repaired | 120 |
| sin200 | 200 laws with sin or cos, 300 rows as drawn before, lowest seeds: all 113 of 870,120-870,359, all 55 of 870,000-870,119, 32 of 850,012-850,359 that are not in n1800 | main-next, repaired | 120 |
| fam400 | family 810,000-810,199 and 811,500-811,699, drawn on the host by audit/family.py, checked by hash | main-next, repaired | 120 |
| vasst | its 90 raw sets, **after the grading, report only, no mark**: the defect was found on them | all three | 200 |

- More laws with 3-4 inputs than the generator gives (52%), on purpose: there the scan is dear. So the 1,800-row numbers are not an average over the generator.
- The laws of n1800 are those on which the scan was developed (850,000 block); a331ec8 has no such advantage. This helps main-next and the repair alike against a331ec8. New are only rows and noise.
- sin200 and fam400: the scan was chosen and tested on these laws, and main-next became the default because of its results on part of them, so the comparison is, if anything, hard on the repair. The stored rows have the old prior share and don't stand in: main-next is fitted again.
- sin200 shows whether the scan's gain survives, not harm elsewhere; for that fam400.
- 810,000-810,199 were seen by both the combined candidate and w = 1/2 during development.
- Sizes were raised before any fit, by decision of the coordinating session, because of the pass rates below (n1800 100 -> 200, sin 100 -> 200, family 200 -> 400). No further enlargement.

## Marks, all needed (80% intervals, flat posterior, audit/posterior.py; grader diag/start_grade.py, tested on the true equations and on planted losses)
| | mark |
|---|---|
| 1a | n1800, repaired against a331ec8, right answers: lower end above -3 points |
| 1b | the same, squared error in range: upper end of the rise below .01 |
| 2 | n1800: of the laws a331ec8 has right and main-next loses, the repair has at least half, and it has more right answers than main-next in all. Fewer than 3 such laws: "not testable", counts neither way |
| 3a | sin200, repaired against main-next: at most 3 right answers fewer (a count, also on 200 laws) |
| 3b, 3c | sin200: lower end above -3 points; upper end of the rise in error below .01 |
| 3d | sin200: median time at most +10% |
| 4a-4e | fam400, repaired against main-next: the five no-harm limits of notes/sine_test.md (grid-audit) |

## How the result is read, fixed before the run
Each mark has one of three outcomes:
- **met:** as in the table.
- **harm shown:** the whole 80% interval lies on the wrong side of the limit. Counts and medians (3a, 3d, 4b, 4c, 4d) get an interval too: 3a from the change in right answers, times and counts by bootstrap over the sets.
- **not shown:** in between.

| outcome | reading |
|---|---|
| all marks met | passed |
| no harm shown, mark 2 met, something not shown | reported to the owner as exactly that, with the advice of the coordinating session and of the auditor |
| any harm shown | not passed |
| mark 2 missed | not passed: the cure is not shown |
| fewer than 3 laws lost by main-next, all else met | marks met, but the cure was not testable |

**No second test on the same sets.**

Printed without a mark: overlong equations, failures, main-next against a331ec8, the starts reached and their times (in every row), how often the first start alone uses the limit.

## What the marks can show, computed before the run (diag/start_power.py)
Chance that an **equally good** repair meets them: as good as a331ec8 at 1,800 rows, as main-next at 300 rows and on the family. Simulated from real pairs of the last sine test, the two versions swapped at random per set. "Changes" = answers that differ, against that test.
| changes | 1a | 1a + 1b | 3a - 3c, 200 laws (100) | 4, 400 sets (200) | whole test |
|---|---|---|---|---|---|
| as many | 60% | 54% | 58% (40%) | 92% (75%) | 28% |
| half | 80% | 78% | 76% (56%) | 99% (81%) | 56 - 59% |
| a quarter | 95% | 95% | 94% (73%) | 100% (85%) | 83 - 89% |

- Assumed: main-next loses 5 - 10 of 100 laws at 1,800 rows and gains 2 - 5; the parts are independent; the time marks count as met. So the true rates are a little lower. Simulation error about 2 - 3 points.
- Expected, not measured: many changes at 1,800 rows against a331ec8, few at 300 rows and on the family.
- A repair worse than a331ec8 by 4 points (2% against 6%) meets 1a in 5% of cases.
- Mark 2 looks at laws chosen because main-next failed there once; part of a gain on them is chance, therefore also the total.

If mark 2 is not testable, this test says nothing about whether the repair cures the loss at 1,800 rows.

## The cost of computing the scan
Measured by the auditor before the test, on six laws outside it (850,001-850,009, 1,800 rows, one draw): 2 - 27% of a noise model's time, once 66%. A variant that computes the scan only after the other starts was not better: on 4 of 6 laws it then never computed it, and lost one sine law the repair finds. So the patch stays. **The larger problem is older: on 4 of 6 laws the first start alone uses all the time left, in a331ec8 too.** A share of the time per start is the next, separate step, after this test.
Left as it is for this test. Every row holds its seconds; reported by number of rows and inputs, also as a share of the limit. If the repair misses only through that, it is the next, separate step.

## Runs
`HOST=name bash diag/start_run.sh main 40 K [K ..]` in a checkout of the host's own branch at the frozen commit; K = 0 .. 39. Two fits side by side, 8 GB each at most. Parts are pushed unread to results/start_fix/. Then `vasst 10 K`, K = 0 .. 9, after the grading. `dry 1 0` tries a host (4 sets outside the test at 20 s: y <= 0 at 1,800 rows, y <= 0 with sin / cos at 300 rows, a family set, a VaSST set).
Driver and grader stop if over 5% of the rows are not ok, or if a set has no good row in any version: a fault of the driver hits all versions alike and would not show in a comparison. Found by the auditor before any run: every fit with some y <= 0 ended as a crash (numpy bool in the row); the first dry runs had y > 0 only.
Grading: `AUD=.. GL=.. python diag/start_grade.py main OUT ROWS..`, refused unless all 1,800 rows (600 + 400 + 800) are there once.
The host factor is measured with two jobs at once, as the fits run (before: four).

## Deviation (24 December, written before any row of it was seen here)
The vasst block runs before main is graded, because access to the rented machines ends: 45 parts instead of 10, one machine with 4 CPUs and 8 GB per part, Python 3.12 instead of 3.13, driver and code unchanged. It stays a report without a mark, and is opened only after the grading of main. With 8 GB for two fits side by side a fit can fail for memory; the driver records that.
