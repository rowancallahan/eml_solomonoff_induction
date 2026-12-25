# Near-tie note: trial (written before the counted run)

`near.py` (output only; model, prior, scores and search unchanged). For each term of the reported equation it looks for an equation with this one term exchanged whose exact score is at most ln(20) below: among the scored equations of the fit, with an input exchanged for one correlated above .8, or with another form of the same input(s). One line per term, at most 3 alternatives. Odds compare two equations only.
A line also appears when the alternative scores HIGHER (the search missed it), and for exact copies of an input.

**Data**: the semi-synthetic laws of real-data (notes/semi_real.md), normal noise, SEMI_BASE = 842,000, refitted with the combined candidate (be9cfad8 + notes/combined.patch), 120 reference seconds. 37 of the 39 tables: the two UCI tables (8 laws) cannot be downloaded on this host. 148 fits, 3 cannot be graded (rule of real-data) -> 145 laws. Built and tried on rehearsal laws (base 0) only: 18 laws, 0 to .3 s per note; the fast ranking and the exact score of every candidate gave the same lines in all 18 (near_check.py).

**Marks (proposed by the coordinating session, fixed now)**
1. Useful: the note names a detectable planted term that the equation misses in at least one third of the laws that are not right. "Names" = one of the alternatives shown matches the term by the grader's own rule.
2. Short: at most 2 lines per equation in the median.
3. Reported without a mark: share of the fully right laws where it speaks (needless), with and without lines on exact copies only; seconds.

**Expected**: mark 1 is near the ceiling. In the stored fits the right equation was within 3 nats in 19 of 49 wrong laws (and in 4 more the search had missed a better one), and 16 of 53 miss no term at all, only hold a wrong one, so nothing can be named there. A failure would therefore not say that the note is wrong, only that single exchanges cover too few errors.

## Result (148 fits, 145 laws graded: 97 right, 48 not; results/near_ties)

| measure | value | mark |
|---|---|---|
| names a missed true term, of the wrong laws | 13 of 48 = 27% (95% 17 to 41%) | one third: **NOT MET** |
| lines per equation, median (mean, 90%, max) | 1 (.8, 2, 4) | at most 2: met |
| speaks on fully right laws (needless) | 37 of 97 = 38%; 33% without lines on exact copies only | none |
| seconds per note, median (90%, max) | .02 (.09, 1.4) | none |

- 15 of the 48 wrong laws miss no term, they only hold a wrong one, so nothing can be named there. Of the 33 with a missed term 13 are named (39%). This is a description, not the mark.
- Of the 64 lines in wrong laws most do not hold the truth: 14 of 63 missed terms are named, and a shown alternative is no more to be believed than the reported term.
- The note speaks in 83% of the wrong and 38% of the right laws, so a line is some evidence that the equation is not settled. With odds up to 3 to 1 only: 28 of 48 wrong, 11 of 97 right, but then only 7 of 48 wrong laws are named (chosen after the result; it would need fresh laws).
- In 2 laws (33, 34) an alternative scores higher than the reported equation, by up to 18 to 1: small search misses. The note does not change the answer.
- The rows are right / wrong in the same laws as the stored a331ec8 fits: the combined candidate gains and loses none of the 145.

**Course of the run.** It stopped after 31 laws on a fault in the wording (alternatives more than 1,000 to 1 better; the choice of lines was not touched) and I saw the grades of 30 of them then. After the first restart leftover fits disturbed the speed measurement; its 3 rows were dropped and run again. Speed factors of the counted rows 1.44 and 1.40.
**Not covered**: the 8 laws of the two UCI tables.

**Reading.** By the mark fixed beforehand the note is not useful enough to be recommended on the ground that it finds the true term. What it does show is which terms are unsettled.

# Confirmation as a warning (written before the seeds are known)

Question: does a line warn that a term is not settled? One run on fresh laws, then the topic is closed either way. Wording neutral ("Not settled between x2 and sqrt(x2), 2 to 1 for the first."), nothing says which one is true.
**Fixed now**: near.py with ODDS = 3 (the only other change is the wording), one line per term, at most 3 alternatives; a line on exact copies counts as speaking, and so does an alternative with a higher score. Same generator, normal noise, same 37 tables, combined candidate, 120 reference seconds, 148 laws on new seeds from the auditor. Law numbers as before (0-155 without the UCI tables), laws with a term that is constant on the grading rows leave.
**Mark, both needed**: it speaks on at least 40% of the laws that are not right (lower end of the 80% Wilson interval over laws >= .40) and on at most 20% of the right ones (upper end <= .20). Reported: median number of lines. With 48 and 97 laws this asks for about 24 and at most 14.
For comparison, the old laws under this limit: 28 of 48 (80% 49 to 67%) and 11 of 97 (8 to 16%), median 0 lines; the limit was chosen on them, so they do not count.

**Seeds** (from the auditor, after the text above was pushed): SEMI_BASE = 841,000. The auditor's remarks, added before the run: these are new laws in KNOWN tables, not new tables; four laws share a table, so the Wilson interval is somewhat too narrow: an 80% interval that resamples tables is given beside it, without a mark, and it is said if the mark passes by the Wilson interval only.

## Result of the confirmation: MARK MET (148 fits, 146 laws graded: 87 right, 59 not; results/near_ties/near841.jsonl)

| | speaks | 80% Wilson, laws (the mark) | 80%, tables resampled (described) | asked |
|---|---|---|---|---|
| laws not right | 35 of 59 = 59% | 51 to 67% | 48 to 69% | at least 40% |
| fully right laws | 9 of 87 = 10% | 7 to 15% | 6 to 15% | at most 20% |

It passes by both intervals. Lines per equation: median 0, 90% 1, max 5. Seconds: median .02, max 2.9. 4 of the 9 right laws with a line only have lines on exact copies of an input.
- **New laws in KNOWN tables**: the 37 tables are those on which the limit was chosen. Nothing is shown about new tables, nor about the family or real y.
- Where it speaks the equation was not right in 35 of 44 laws (80%); where it is silent it was right in 78 of 102 (76%). Silence is no confirmation: 24 of the 59 wrong equations carry no line.
- It does NOT point to the truth: a shown alternative is a missed true term in 6 of 59 wrong laws (10%).
- In 2 laws an exchange scores higher than the reported equation: 47 (cellulose, 1.1 nats) and 83 (ames_housing, 2.4 nats).
- Laws 2 and 38 cannot be graded (a term constant on the grading rows). No restart, no change after the seeds were known; speed factor 1.38 before and 1.39 after.
The topic is closed; whether the line goes into the output is the owner's decision.

# The rates in main-next 3 (written 25 December, before any fit)
Suggested by the auditor. **Description only, no mark**; the topic stays closed, nothing about the note changes by the outcome. Question: do the 59% (equations not right) and 10% (right ones) hold with the present default?
The same 148 laws (SEMI_BASE = 841,000, open since they were graded), the same runner and grader (near_run.py, unchanged), 120 reference seconds, 4 at a time; version main_next3 (infer.py 5e8f56a09b370a60, near.py f6c3188fc3f7f7c3). Counted: the lines without the clock, as in the confirmation; fits that the output would leave without a note (lognormal or exp output) are named. **Not fresh:** these laws confirmed the note, and the 37 tables are those of the choice of its limit. Differences to the confirmation mix the new prior share, the search and the clock.

## Result (25 December; 148 fits, 146 laws graded: 88 right, 58 not; results/near_ties/near841_next3.jsonl, near841_next3_graded.json)
| the note speaks | confirmation (old prior share) | main_next3 | 80% Wilson, laws | 80%, tables resampled |
|---|---|---|---|---|
| equations not right | 35 of 59 = 59% | **36 of 58 = 62%** | 54 to 70% | 52 to 72% |
| fully right equations | 9 of 87 = 10% | **6 of 88 = 7%** | 4 to 11% | 2 to 12% |

- **The rates hold in main_next3 on these laws.** They are not fresh, so this shows that the change of version did not break the note; it is no new confirmation.
- Where it speaks the equation is not right in 36 of 42 laws (86%); where it is silent it is right in 82 of 104 (79%). Silence is still no confirmation: 22 of the 58 wrong equations carry no line.
- It still does not point to the truth: a shown alternative is a missed true term in 7 of 58 wrong laws (12%).
- 5 of the 6 right laws with a line only have lines on exact copies of an input.
- It speaks on 38 laws in both versions, on 6 only in the old and 4 only in the new one. Right answers 87 -> 88 (gained 18, 32, 143, lost 20, 102).
- All 148 reported equations have normal noise without the exp output, so the output shows the note for all of them. Lines per equation: median 0, 90% 2, max 5. Seconds without the clock: median .02, max 3.8.
- The first start stopped after 6 laws (package rdata not on the path); these rows are kept. Speed factor 1.69 for them, 1.75 for the others, 1.70 at the end.
