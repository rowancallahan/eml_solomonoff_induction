# What would normal noise as the only noise cost where lognormal noise is true? (written before any counted fit)

**Sets.** Side 1, lognormal is true: 843,000-843,199 (`family_logn.py`, conditions of the auditor, notes/family_plan.md on grid-audit). Half A (even seeds): the family's laws with a constant that keeps f > 0; half B (odd): power laws, products, exp of a sum. s = .05, .1, .2, .4. Side 2, normal is true: the 39 sets with y > 0 among 810,000-810,299 and 811,500-811,999, chosen by y only (810,300-810,599 are reserved by other sessions, 811,000-811,499 by the auditor).
**Arms.** `now`: normal and lognormal, the higher evidence answers. `normal only`: the normal one. Both come from ONE fit (`logn_run.py`), so normal only uses half the time; as a default it could use all of it. That makes the harm shown here an upper estimate as far as time matters.
**Measures.** Right terms (family_grade.py); squared and absolute error against BOTH targets: the mean f exp(s^2 / 2) and the median f. Relative to the variance / mean absolute deviation of the target, capped at 1.

**Marks, on the 200 sets of side 1, unit = set.**
- Harm in terms: right terms fall by 3 of 100 or more (median) with the 80% interval above 0.
- Harm in error: squared error against the MEAN (the target squared error has) rises by .01 or more with the 80% interval above 0. A lognormal answer prints the median, so before this comparison it is multiplied by exp(v / 2), v = its own residual variance of log y on the training rows (no truth in it). Otherwise even the true law would be charged .091 at s = .4 (rehearsal sets) by the choice of target alone. As printed, against both targets: described.
- Right terms are also given for the sets with at least one detectable term.
- "No harm of that size" is said only if the 80% interval stays below the amount; otherwise open.
- Halves A and B, the four s, the median as target, absolute error, extrapolation and side 2 are described, without a mark. Side 2 has only 39 sets and will hardly decide anything.
- Side 1 is a stress case: how often lognormal noise is true in real data is not known from it. Nothing is adopted by it.

**Generator tested** on rehearsal seeds 843,900-843,959 (never counted): every true equation is graded right (60 of 60); one exponent + .2 (exp: one coefficient x 1.5) and one factor missing are graded wrong (28 of 28 each); the form an exp output prints is right (28 of 28). A first draft gave only linear laws in half A, because even seeds always met the same cell of the family; corrected before the block was fixed. Of the counted block only counts of types and detectable terms were looked at:

Counter({('AL', 0.2): 13, ('AM', 0.2): 13, ('AL', 0.4): 13, ('Bexp', 0.2): 12, ('AL', 0.05): 12, ('AM', 0.05): 12, ('AL', 0.1): 12, ('Bexp', 0.4): 11, ('AM', 0.4): 10, ('Bpower', 0.05): 10, ('AM', 0.1): 10, ('Bproduct', 0.2): 9, ('Bpower', 0.1): 9, ('Bexp', 0.1): 9, ('Bproduct', 0.05): 8, ('Bproduct', 0.4): 8, ('Bpower', 0.4): 7, ('Bproduct', 0.1): 6, ('Bexp', 0.05): 6, ('Bpower', 0.2): 5, ('AN', 0.4): 3, ('AN', 0.1): 2})
detectable terms 438 of 1198 | median N, p 181.5 96.0

**After the auditor's reading (before any fit):** inner seeds of half A are 844,000 + i, reserved for this, not 10^9 + i, so half A was drawn again; the correction exp(v / 2) in the mark. Test with the true law in place of a fit, 80 rehearsal sets (`logn_run.py check`): error against the mean as printed .0001 / .0005 / .007 / .091 at s = .05 / .1 / .2 / .4, corrected .0000 / .0000 / .0004 / .0014; largest single value .008.

**Restart (nothing graded):** the first start measured a host factor of 4.57 because another job of mine ran beside it, so its fits would have had about 2.5 times the planned time. Stopped after a few fits, rows discarded without grading, started again on the idle host.
