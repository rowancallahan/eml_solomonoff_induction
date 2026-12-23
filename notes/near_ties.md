# Near-tie note: trial (written before the counted run)

`near.py` (output only; model, prior, scores and search unchanged). For each term of the reported equation it looks for an equation with this one term exchanged whose exact score is at most ln(20) below: among the scored equations of the fit, with an input exchanged for one correlated above .8, or with another form of the same input(s). One line per term, at most 3 alternatives. Odds compare two equations only.
A line also appears when the alternative scores HIGHER (the search missed it), and for exact copies of an input.

**Data**: the semi-synthetic laws of real-data (notes/semi_real.md), normal noise, SEMI_BASE = 842,000, refitted with the combined candidate (be9cfad8 + notes/combined.patch), 120 reference seconds. 37 of the 39 tables: the two UCI tables (8 laws) cannot be downloaded on this host. 148 fits, 3 cannot be graded (rule of real-data) -> 145 laws. Built and tried on rehearsal laws (base 0) only: 18 laws, 0 to .3 s per note; the fast ranking and the exact score of every candidate gave the same lines in all 18 (near_check.py).

**Marks (proposed by the coordinating session, fixed now)**
1. Useful: the note names a detectable planted term that the equation misses in at least one third of the laws that are not right. "Names" = one of the alternatives shown matches the term by the grader's own rule.
2. Short: at most 2 lines per equation in the median.
3. Reported without a mark: share of the fully right laws where it speaks (needless), with and without lines on exact copies only; seconds.

**Expected**: mark 1 is near the ceiling. In the stored fits the right equation was within 3 nats in 19 of 49 wrong laws (and in 4 more the search had missed a better one), and 16 of 53 miss no term at all, only hold a wrong one, so nothing can be named there. A failure would therefore not say that the note is wrong, only that single exchanges cover too few errors.
