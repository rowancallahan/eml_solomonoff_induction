# Time patch: every step gets its part of the time
Why: notes/start_fix.md. At 1,800 rows computing the sine scan and the first one or two starts can use up the limit; late answers count as failures. On main-next (a331ec8 + main_next.patch of synthesis 2795a7fc). Prior, evidence and the moves of the chains are untouched.

## What changes (notes/time_A.patch, time_B.patch)
1. **Parts of the time:** `part(n, f)` runs f with 1 / n of the time that is left. In the first round of peel: 1/6 for computing the scan; then the starts (chains' state, 3 pilots, the scan's sum last), each an equal part of what is left, one more part being kept for all that follows. What a step leaves goes to the next, so the last start gets half of the rest. No tuned number.
2. **Adopting:** the best state and the best finite one always, the others (30 best) only while there is time.
3. **A repair:** a structure not scored for lack of time was remembered as impossible (-inf) for the rest of the fit. It is no longer remembered.

A and B differ in one place: when only one start is left to improve (all rounds after the first), A gives it half of the rest and keeps half for the second chains; B gives it everything, as before.

## Development (open laws, no claim)
200 open laws at 1,800 rows (block n1800 of the last test), limit 120 reference s, A and B in turn on the same host: `HOST=name bash diag/time_run.sh dev 12 K [K ..]`, K = 0 .. 11.
A first look at 20 of these laws, 13 of them picked because the versions had differed, showed no difference between A and B, and none against main-next in the number right.
**Rule of the choice, written before the run:** overruns (over 125 s) as failures.
1. More right answers by at least 4 laws wins. 2. Else the lower mean squared error, if they differ by more than .005. 3. Else A (the two are equally long; A keeps time for the second chains).
**No test is asked for if the chosen one** has fewer right answers than main-next's stored rows on the same laws (131 with overruns as failures, 138 without), by either reading: then I report that instead.
Everything seen on these laws is development: they were used three times now.

## Checks
- Repair 3 alone, no time limit: 16 of 16 sets identical to main-next in log posterior, equation, logZ and number of states (8 laws with sin / cos of sin200, family 810,000-810,007).
- The runner from a fresh clone: set-up, 12 of 12 fits ok in both tries, but the host (speed factor 5.0, 2.2, 1.4) drifted twice, so the part was given up as designed and only .drift files were pushed. The row check passes on those rows. A part that ends well was not seen with this driver; the runner is that of the last test, only driver, folder and results are other.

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

At 300 rows a331ec8 is reported beside it, without a mark. The groups with and without sin / cos, late answers, overlong equations, the starts reached and the sets with more inputs than rows are described.
**Reading**, as before: each mark is met, harm shown (whole interval on the wrong side) or not shown. Passed = all met. Any harm shown = not passed. A missed = not passed, "not shown to be better". A met, no harm shown, but something not shown = to the owner as exactly that. No second test on the same laws.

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
