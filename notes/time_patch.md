# Time patch: every step gets its part of the time
Why: notes/start_fix.md. At 1,800 rows computing the sine scan and the first one or two starts can use up the limit; late answers count as failures. On main-next (a331ec8 + main_next.patch of synthesis 2795a7fc). Prior, evidence and the moves of the chains are untouched.

## What changes (notes/time_A.patch, time_B.patch)
1. **Parts of the time:** `part(n, f)` runs f with 1 / n of the time that is left. In the first round of peel there are 7 steps: computing the scan, 5 starts (chains' state, 3 pilots, the scan's sum last) and all that follows. The scan gets 1/7 of the time left, then each start an equal part of what is left. **Not in a part:** set-up and the three pilots before their improvement (over a quarter of the time left in 9 of 200 fits, the auditor's count); a pilot cut short gives no start at all, so cutting it would waste its time. What a step leaves goes to the next, so the last start gets half of the rest. No tuned number.
2. **Adopting:** the best state and the best finite one always, the others (30 best) only while there is time.
3. **A repair:** a structure not scored for lack of time was remembered as impossible (-inf) for the rest of the fit. It is no longer remembered.
4. **A cut scan goes on:** its result was kept for the whole fit, also when the clock had cut it. Now the number of finished waves is kept with it, and the next peel goes on from there.
5. **Starts without a score** (the deadline passed before the first exact fit) are left out; they made the fit crash.

A and B differ in one place: when only one start is left to improve (all rounds after the first), A gives it half of the rest and keeps half for the second chains; B gives it everything, as before.

## Two defects of the first draft (c5307ea), found by the auditor
4 and 5 above: the draft remembered a cut scan as finished, and crashed when the deadline passed while Peel was built. Both came from my patch: main-next drops such a start, and there a cut scan meant the end of the fit. The development run on c5307ea was stopped; **none of its rows is used**, nor the first look below, which was on the draft too.
Changed at the same time: the scan's part is 1/7, not 1/6. The rule "equal parts for the steps still to come" was miscounted. It was not chosen by any result.
`diag/time_check.py` (run in the folder of the code): `late` and `memo` fail on the draft and pass on A and B; so do the two checks of the auditor's audit/time_check.py. `same`: without a limit the scan equals main-next's on 3 sets. `fuzz`: 24 fits with limits of .3 to 12 s, three noise models, 4 and 20 inputs, no crash, for A and for B. `check_v2.py kernelcheck`: output identical to main-next.
Seen on the way, not changed: with an exactly doubled input column the scan finds nothing (no finite score), in main-next too.

## Development (open laws, no claim)
200 open laws at 1,800 rows (block n1800 of the last test), limit 120 reference s, A and B in turn on the same host: `HOST=name bash diag/time_run.sh dev 12 K [K ..]`, K = 0 .. 11.
A first look at 20 of these laws with the draft, 13 of them picked because the versions had differed, showed no difference between A and B, and none against main-next in the number right. It is void (see above).
**Rule of the choice, written before the run:** overruns (over 125 s) as failures.
1. More right answers by at least 4 laws wins. 2. Else the lower mean squared error, if they differ by more than .005. 3. Else A (the two are equally long; A keeps time for the second chains).
**No test is asked for if the chosen one** has fewer right answers than main-next's stored rows on the same laws (131 with overruns as failures, 138 without), by either reading: then I report that instead.
**Also reported** (asked for by the auditor): a start cut by its part without a gain ends the rounds of that peel; the time then goes to the second chains. Fits that end with over 20% of the limit left after such a cut, and how many of them are wrong. This does not enter the choice; a repair would need a new development run.
**The variant under test** is then written as a constant in diag/time_drive.py; until then the driver refuses the test.
Everything seen on these laws is development: they were used three times now.

## Checks
- Repair 3 alone, no time limit: 16 of 16 sets identical to main-next in log posterior, equation, logZ and number of states (8 laws with sin / cos of sin200, family 810,000-810,007).
- Repaired A against start_fix (the same starts in the same order), no time limit: 10 of 10 sets identical in log posterior, equation, logZ and number of states. So with enough time the patch changes only the order of the starts.
- The runner from a fresh clone, with the repaired patches (e15b757d, and again de158a93, the commit of the development run): 12 of 12 rows, no drift, part complete, pushed to a local folder. (An earlier try on the draft drifted twice and was given up, as designed.)

## RESULT of the development, graded once by the rule above (24 December): NO TEST IS ASKED FOR
200 open laws, 1,800 rows; 400 of 400 fits, none crashed. main-next and a331ec8 are the stored rows of the last test (other hosts, other day). results/time_patch/.
| | a331ec8 | main-next | A | B |
|---|---|---|---|---|
| right, late = failure | 130 | 131 | 128 | 128 |
| right by the equation | 133 | 138 | 142 | 141 |
| late answers | 6 | 8 | 15 | 13 |
| squared error, late = failure | .0519 | .0536 | .0877 | .0782 |

- Choice: right equal, error .0093 lower for B, so **B** by rule 2 (all of it from two late answers fewer; by the equation the two are the same).
- **Stopped by the rule:** B has 128 right, main-next 131. By the equation 141 against 138: three laws, not shown to be a gain.
- The parts of the time work: no first start used the whole limit alone; computing the scan took at most 16% of the limit; the scan's sum was never begun in time in 4 of 321 searches (106 of 321 with start_fix).
- Cut climbs (the auditor's question): 243 in 83 fits of A, 108 in 56 of B; no fit ended with over 20% of the limit left after one.

**Why more late answers.** Because the first peel leaves time, more searches reach the second chains (249 and 233 of 321, main-next 165). Preparing them (`Model.build`) checks the clock only after its library step. On two late laws, run again with diag/time_overrun.py, it took 53 and 60 s and ended 15 and 23 s after the deadline. In the stored rows the second chains ended more than 5% of the limit too late in 14 of 15 late fits of A, 13 of 13 of B, and also **8 of 8 of main-next** (a331ec8: 3 of 6).
So the patch did not make this defect; it meets it more often. The list of steps without a time check was not complete when I wrote the patch.
These 200 laws have now been used four times.

## The test (draft of the marks, 24 December, before the variant is chosen and before any fit; to be read by the auditor)
| block | sets | versions | limit |
|---|---|---|---|
| time1800 | 200 closed laws, 870,800-871,066, drawn by the auditor: 140 with 3-4 inputs, 60 with 1-2; 1,800 rows | a331ec8, main-next, patch | 120 |
| time300 | the same laws, the first 300 of the same rows | the same three | 120 |
| fam400 | family sets of the last test, 167 of the 400 with more inputs than rows | main-next, patch | 120 |
| vasst | its 90 raw sets, report without a mark, after the grading | all three | 200 |

**Overruns.** An answer after 125 reference seconds is late. *As failure:* not right, error 1. *Equation alone:* judged as if in time. The first decides the claim "better", because a user waits too; the second must show no harm. The laws without any late answer are reported beside both.
**The two sizes are graded apart, never pooled**; they are the same laws.
"Not worse" always means: lower end of the 80% interval for right answers above -3 points, and upper end of the rise in squared error below .01 (flat posterior).

| mark | |
|---|---|
| **A better than main-next, 1,800 rows, late = failure** | right: whole 80% interval above 0 and estimate at least 3 points, OR error: whole interval of the fall above 0 and estimate at least .01; and not worse in either |
| B not worse than a331ec8, 1,800 rows, late = failure | |
| C no harm by the equation alone, 1,800 rows | not worse than main-next, not worse than a331ec8 |
| D no harm at 300 rows, late = failure | not worse than main-next; median time at most +10% |
| E family | the five no-harm limits, as in the last test |

At 300 rows a331ec8 is reported beside it by the same reading, without a mark; harm shown there goes to the owner by name. The groups with and without sin / cos, late answers, overlong equations, the starts reached and the sets with more inputs than rows are described.
**Reading**, as before: each mark is met, harm shown (whole interval on the wrong side) or not shown. Passed = all met. Any harm shown = not passed. A missed = not passed, "not shown to be better". A met, no harm shown, but something not shown = to the owner as exactly that. No second test on the same laws.
**The claim, fixed now.** If all marks are met, "better equations" is said only if the equation alone, against main-next at 1,800 rows, shows the gain of A as well (same rule). Else: "answers in time more often, equations not shown to be better". Three late answers fewer are already .015 of error.
**VaSST, 90 raw sets of 6 laws:** no mark, but its reading is fixed: the stated limit "large laws with many rows" is dropped only if the patch is not worse there than a331ec8, lower end of the 80% interval above -3 points; otherwise it stays, whatever A says. The interval is drawn over the 6 laws (random weights on laws), not over the sets. Late there: after 208 s (limit 200, same ratio).
**Crashed fits** count as wrong, error 1, and are listed; more than 1% crashed in any version stops the test.

### Chances, before the run (diag/time_power.py, simulated from the rows of the last test, 200 laws)
| the patch is really | A | not worse than a331ec8 (B) | equation alone (C) | A, B, C together |
|---|---|---|---|---|
| equal to main-next | 14% before "not worse" | 47% | about 60 - 70% | **10%** |
| better: no late answers but 1% | 77% | 85% | 88% | **67%** |
| better: that, and half of the lost laws back | 89% | 94% | 100% | **83%** |
| better: that, and all of them back | 98% | 94% | 100% | **90%** |

- "Equal" is made from main-next and the start_fix version swapped per law; these differ more than two equal versions would, so the 10% is a rough figure.
- "OR" in A gives two ways to pass; the 14% and 10% hold it already.
- D for an equal patch: about 100% (few answers change at 300 rows). E was met with room last time.
- A may be met only because late answers get fewer. That is a real gain for a user, but not a better equation; the report says which of the two it is.
