# The new version once on the 103 measured development sets: plan, before any fit

**What runs.** 103 sets x 5 folds = 515 fits, `real_next.py`. Code: a331ec8 + notes/main_next.patch of synthesis (combined candidate, w = 1/2; commit and hash follow once its check has passed) + patches/dense4.patch, which changes neither search nor equation (check_dense4.py). One fit gives the equation, "many small effects" and the odds between them. Rows, folds, budget (120 reference seconds, .92 of it ours) as before; 3 fits side by side instead of 4, for memory; a fit that is not ok stops the run. The hash of the five code files is in every row. Nothing of the sealed half (data/real_split.json) is loaded. One run, no variants.

**Against stored rows** (results/real_runs.csv): old equation (a331ec8), old with "more evidence", Operon (operon_mdl), PySR (pysr_pick), TabPFN, boosting, ridge, lasso, spike and slab (boom_all).

**Compared**, each set one unit, error over all held-out rows / that of the training mean (squared) or median (absolute), capped at 1; 80% and 95% intervals from audit/posterior.py, amount .01:
1. Main: gain of the new equation over the old equation, squared error, 103 sets. "No harm" needs a 95% lower end above -.01; "gain" needs the 95% interval above 0. Else: open.
2. The new equation, without and with the line, over every other method. With the line = the prediction of whichever has the higher evidence.
3. The same in absolute error.
4. Means by cell (wide or not x sparse, dense, unclear, nls). Three cells have 4 to 7 sets: described, no claim.
5. Length (tokens, median): new, old, Operon, PySR.
6. The five largest losses and gains by name.

**Limits, known now.** Old and new fits come from different hosts and times, so the difference contains rerun noise, not measured here. These sets have been looked at many times: this is a check for harm, not proof of a lead. Real sets have no known truth, so nothing here says whether the terms are right.

**Report checked:** the old fits given in as new ones: difference 0, and the intervals published before come out again (ridge -.009 to +.066, Operon -.040 to +.023, TabPFN -.147 to -.089).

**Time:** about 6 h on one host; earlier budgets were often not used up on small sets.

**Start, 24 December 00:33 UTC.** Code: a331ec8 + main_next.patch (synthesis 2795a7fc, blob a3a784c7) + patches/dense5.patch, hashes in patches/dense5.sha256. The auditor found 29 of 30 and 20 of 20 equations the same as in the version tested before; synthesis' longer check still runs. If it changes an answer, these rows are thrown away unread. Nothing is graded before all 515 rows exist. Four parts, each with its own host factor.
