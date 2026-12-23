# Full runs of w = 1/2 (step 1 started 23 December after the owner's yes; step 2 waits for the coordinator)
Until now everything about w is re-ranked: one search under the present prior. These runs search under w = 1/2. Both arms in turn on the same host (`full_w.sh`), report `full_w_report.py`. Other knobs as now. Search: a331ec8, or 2afce91 (CAND=1) if it is adopted by then; the same for both arms and all shards.

**Known before the start: w = 1/2 FAILED the committed guard on nearly linear laws (62 against 66 right of 96; extrapolation +.0075). A yes of the owner accepts that cost; these runs measure it properly, they do not repeal it.**

**Step 1, development, 501 data sets, 1,002 fits.** Four hosts, K = 0..3: `bash full_w.sh NAME K 4 near,laws,dev`. About 5.2 h of one host, 1.3 h on four (mean seconds per fit: nearly linear 47, laws 75, family 40; 3 at a time).
Purpose: does the re-ranked value hold? Cheap values: family .1774 -> .1506, right 134 -> 143, hidden terms 79 -> 78; laws 154 -> 156; nearly linear 66 -> 62. If the family gain in error is below half of the cheap one (.013), or the hidden terms fall by more than 3 of 112, step 2 is not run and that is the report.

**Step 2, final block, once: 810,300-810,499, 200 sets, 400 fits.** `FINAL=yes bash full_w.sh NAME K 4 final`. About 100 min of one host, 25 min on four. Marks (posterior.py, 80% intervals, its prior for own variants):
1. One of the two goals ahead by rule B (in force for own versions; relayed by the coordinator 23 December, written in before any row was graded): lower end of the 80% interval above 0 AND best estimate at least the amount, .01 in error or 3 points in right answers. The strict form (lower end above the amount) is printed beside it.
2. The other goal not BEHIND (upper end not below 0).
3. Hidden mild terms found: not down by more than 3 per 100 detectable ones.
4. False symbolic terms per L set at most .05.
5. Median time at most +10%.
Beside it, no mark: L alone (error; closeness to the linear packages), M, N, N < p, false linear terms on L, extrapolation; the nearly linear laws and the 205 laws from step 1 in the same table; the chosen setting once on the dense block 840,000-840,099 (grid-audit 9d3523c), which opt_run.py does not know yet.
Whatever comes out is reported. Adoption is the owner's decision.

**Independent of the base (added before any run):** every mark compares w = 1/2 with the present prior on the SAME search version, whichever is adopted when the runs start; no mark uses a stored number of a331ec8. The two limits between the steps are fixed numbers for either base: gain in error on the 200 family sets at least .013, hidden terms not down by more than 3. The re-ranked values quoted above are for a331ec8 and are context only.

**Search versions:** step 1 on a331ec8. CAND=2 = a331ec8 + notes/combined.patch (search-additive be9cfad8) + prior_w.patch, for step 2 if it wins its test. full_w.sh stops if the hash of infer.py + model.py differs.
Check of CAND=2: with the present prior it gives the same 8 of 8 family answers as the unpatched combined candidate (log posterior equal to 13 digits). 2 of the 8 differ in the last digit only.

**Step 1b (added 23 December, before any row of step 1 was seen; agreed by the coordinator):** the same two arms on the combined candidate, family 200 and the 96 nearly linear laws, 592 fits: `CAND=2 bash full_w.sh NAME K 4 near,dev`. Reason: the final block would otherwise be the first test of w = 1/2 with that search. The same two limits decide on step 2, read on the version that wins; if the combined candidate loses its test these rows are not used.

## Result of step 1 (23 December, a331ec8, full search in both arms, results/full_w_step1.txt; 501 sets, 1,002 fits, no failure)
| | now | w = 1/2 | improvement, 80% interval |
|---|---|---|---|
| family 200: error | .1772 | .1498 | +.025 [+.019, +.032] |
| family 200: right | 135 | 147 | +5.0 points [+2.7, +7.5] (15 gained, 3 lost) |
| family 200: hidden terms, of 112 | 80 | 79 | |
| 205 laws: right / extrapolation | 154 / .0128 | 156 / .0152 | equal / equal |
| 96 nearly linear laws: right | 65 | 60 | -4.0 points [-6.7, -1.8] (0 gained, 5 lost): BEHIND |
| 96 nearly linear laws: extrapolation | .0472 | .0557 | -.008 [-.013, -.004]: BEHIND |
Both limits between the steps are met (gain .027 against .013; hidden terms -1 against -3). The re-ranked values hold (.027 against .027 in error, +12 against +9 right). The harm on nearly linear laws is confirmed, a little larger than re-ranked (-5 against -4).

## Result of step 1b (combined candidate, results/full_w_step1b.txt; 296 sets, 592 fits, no failure)
Family: error .1770 -> .1499 (+.024 [+.018, +.032]), right 136 -> 147 (+4.6 points [+2.4, +7.0]; 14 gained, 3 lost), hidden terms 79 -> 79 of 112. Nearly linear laws: right 65 -> 60 (the same five lost, none gained), extrapolation .0472 -> .0557. Both limits met. The effect of w does not depend on the search version: under w = 1/2 the two versions agree on which answers are right in all 296 sets, under the present prior in 295 (810191).
Law 764127 (true law scores higher, not found under w = 1/2) is missed by both versions.

**Step 2, hosts (23 December, before the block is run):** three hosts instead of four, runner-8, -9, -10 with K = 0, 1, 2 of N = 3 (67, 67, 66 sets, together exactly 810,300-810,499), about 30 to 40 min, on the search version that wins its test: `FINAL=yes CAND=2 bash full_w.sh NAME K 3 final` (without CAND for a331ec8). The marks are unchanged. The report now refuses an incomplete final block, so it is graded once, with all 200 sets.

**Step 2, version (23 December about 22:10 UTC, written before any row of the block was seen here):** the combined candidate missed one of its four marks (overlong answers 4, allowed 3; graded by the coordinator, not here). So by the rule above the block is run on a331ec8, without CAND, on runner-8, -9, -10. The block tests w = 1/2 on a331ec8 only. If the owner still takes the combined candidate, the evidence for w = 1/2 there is step 1b: on 296 open development sets the two versions agree on which answers are right in 295 sets under the present prior and in all 296 under w = 1/2. That is an argument for carrying the result over, not a sealed test of that combination. It also departs from the line above that the rows of step 1b "are not used" if the candidate loses: they do not enter the marks, only this argument.

## Result of step 2: final block 810,300-810,499, a331ec8, graded once (results/full_w_final.txt; 200 sets, 400 fits, no failure)
All five marks pass. The strict form of mark 1 (lower end above the amount) fails.
| | now | w = 1/2 | improvement, 80% interval | 95% interval |
|---|---|---|---|---|
| error | .1381 | .1197 | +.015 [+.005, +.025] | [-.001, +.031] |
| right | 142 | 146 | +1.7 points [-0.6, +4.1] (10 gained, 6 lost): open | [-1.9, +5.4] |
| extrapolation | .2718 | .2606 | +.008 [-.003, +.021]: open | [-.010, +.028] |
| hidden mild terms, of 146 | 105 | 102 | mark: at most 4 fewer | |
| false symbolic per L set | .04 | .00 | mark: at most .05 | |
| false linear per L set | .00 | .04 | no mark | |
Median time -2%.
Weaker than on the development sets (+.025 in error, +5.0 points right). 95% interval includes 0; probability .76 that the gain exceeds .01.
Looked at after grading, not a test: 156 of 200 sets have the same error, 35 are better, 9 worse. The whole net gain lies in the 52 sets with noise 1 (sum 3.72 of 3.68 over all sets); noise .3 +.66, noise .1 -.69, the latter mostly one set (810447, -.99). On the development sets noise 1 also carried most of it (4.22 of 5.48). By cell the gain is mostly linear data (L .155 -> .124, right 87 -> 91); M has 48 right in both arms; N .045 -> .054 on 10 sets.
Not covered by this block: nearly linear laws (step 1: 65 -> 60 right, BEHIND). The dense block 840,000-840,099 has not been run.

## Decision (relayed by the coordinator, 23 December about 23:25 UTC)
The owner said yes to w = 1/2, adjustable, and to the combined candidate as defaults. The synthesis session builds them as branch main-next. Limits that go with it:
- The final block tested w = 1/2 on a331ec8, not on the combined candidate. For that combination there is only step 1b (296 open development sets) and the argument above. The candidate itself missed one of its four marks (overlong answers 4, allowed 3).
- Final block: error +.015, 80% [+.005, +.025], 95% [-.001, +.031]; right answers +1.7 points, open; the gain lies in the noisiest sets and mainly on purely linear data. Mostly linear data with mild terms: 48 of 90 right either way; hidden terms 105 -> 102 of 146.
- Nearly linear laws get worse: 65 -> 60 of 96 right, extrapolation .047 -> .056 (development sets, both versions).
- This session had recommended keeping the present default for the owner's main case; the decision is the owner's, since it is a stated belief.
