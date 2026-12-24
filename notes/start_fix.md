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
| n1800 | 100 laws of 850,000-850,359 drawn again at 1,800 rows: same law, slope and noise sd, new inputs and noise (rng [seed, 20261222, 1800]); lowest seeds from 850,012 on, 70 with 3-4 inputs, 30 with 1-2 | a331ec8, main-next, repaired | 120 |
| sin100 | 100 lowest seeds of 870,120-870,359 with sin or cos, 300 rows | main-next, repaired | 120 |
| fam200 | family 811,500-811,699 | main-next, repaired | 120 |
| vasst | its 90 raw sets, **after the grading, report only, no mark**: the defect was found on them | all three | 200 |

- More laws with 3-4 inputs than the generator gives (52%), on purpose: there the scan is dear. So the 1,800-row numbers are not an average over the generator.
- The laws of n1800 are those on which the scan was developed (850,000 block); a331ec8 has no such advantage. This helps main-next and the repair alike against a331ec8. New are only rows and noise.
- sin100 and fam200: main-next became the default because of its results there, so the comparison is, if anything, hard on the repair. The stored rows have the old prior share and don't stand in: main-next is fitted again.
- sin100 shows whether the scan's gain survives, not harm elsewhere; for that fam200.

## Marks, all needed (80% intervals, flat posterior, audit/posterior.py; grader diag/start_grade.py, tested on the true equations and on planted losses)
| | mark |
|---|---|
| 1a | n1800, repaired against a331ec8, right answers: lower end above -3 points |
| 1b | the same, squared error in range: upper end of the rise below .01 |
| 2 | n1800: of the laws a331ec8 has right and main-next loses, the repair has at least half, and it has more right answers than main-next in all. Fewer than 3 such laws: "not testable", counts neither way |
| 3a | sin100, repaired against main-next: at most 3 right answers fewer |
| 3b, 3c | sin100: lower end above -3 points; upper end of the rise in error below .01 |
| 3d | sin100: median time at most +10% |
| 4 | fam200, repaired against main-next: the five no-harm limits of notes/sine_test.md (grid-audit) |

Printed without a mark: overlong equations, failures, main-next against a331ec8, the starts reached and their times (in every row), how often the first start alone uses the limit.

## What 100 laws can show, computed before the run
Chance to meet 1a, by the true shares of laws only one of the two has right:
| only repaired | only a331ec8 | chance |
|---|---|---|
| 7.5% | 0% (as the scan on the last 240 laws) | 100% |
| 7% | 3% | 81% |
| 3% | 3% (no difference) | 47% |
| 5% | 5% (no difference) | 39% |
| 2% | 6% (worse by 4 points) | 8% |

**So 1a refuses about every second repair that is exactly as good as a331ec8.** A miss of 1a with a difference near 0 means "not shown", not "worse". 3b has the same width. Mark 2 looks at laws chosen because main-next failed there once; part of a gain on them is chance, therefore also the total.
If mark 2 is not testable, this test says nothing about whether the repair cures the loss at 1,800 rows.

## Runs
`HOST=name bash diag/start_run.sh main 20 K [K ..]` in a checkout of the host's own branch at the frozen commit; K = 0 .. 19. Two fits side by side, 8 GB each at most. Parts are pushed unread to results/start_fix/. Then `vasst 10 K`, K = 0 .. 9, after the grading. `dry 1 0` tries a host (4 VaSST sets at 20 s).
Grading: `AUD=.. GL=.. python diag/start_grade.py main OUT ROWS..`, refused unless all 900 rows (300 + 200 + 400) are there once.
The host factor is measured with two jobs at once, as the fits run (before: four).
