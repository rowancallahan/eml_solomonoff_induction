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
