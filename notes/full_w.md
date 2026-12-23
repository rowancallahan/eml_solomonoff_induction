# Full runs of w = 1/2 (prepared 23 December; start only after the owner's yes)
Until now everything about w is re-ranked: one search under the present prior. These runs search under w = 1/2. Both arms in turn on the same host (`full_w.sh`), report `full_w_report.py`. Other knobs as now. Search: a331ec8, or 2afce91 (CAND=1) if it is adopted by then; the same for both arms and all shards.

**Known before the start: w = 1/2 FAILED the committed guard on nearly linear laws (62 against 66 right of 96; extrapolation +.0075). A yes of the owner accepts that cost; these runs measure it properly, they do not repeal it.**

**Step 1, development, 501 data sets, 1,002 fits.** Four hosts, K = 0..3: `bash full_w.sh NAME K 4 near,laws,dev`. About 5.2 h of one host, 1.3 h on four (mean seconds per fit: nearly linear 47, laws 75, family 40; 3 at a time).
Purpose: does the re-ranked value hold? Cheap values: family .1774 -> .1506, right 134 -> 143, hidden terms 79 -> 78; laws 154 -> 156; nearly linear 66 -> 62. If the family gain in error is below half of the cheap one (.013), or the hidden terms fall by more than 3 of 112, step 2 is not run and that is the report.

**Step 2, final block, once: 810,300-810,499, 200 sets, 400 fits.** `FINAL=yes bash full_w.sh NAME K 4 final`. About 100 min of one host, 25 min on four. Marks (posterior.py, 80% intervals, its prior for own variants):
1. One of the two goals ahead by the minimum amount: lower end of the improvement above .01 in error or above 3 points in right answers. (The owner is deciding on a weaker form, lower end above 0 and best estimate at least the amount; it is printed beside it. The strict form counts until they answer.)
2. The other goal not BEHIND (upper end not below 0).
3. Hidden mild terms found: not down by more than 3 per 100 detectable ones.
4. False symbolic terms per L set at most .05.
5. Median time at most +10%.
Beside it, no mark: L alone (error; closeness to the linear packages), M, N, N < p, false linear terms on L, extrapolation; the nearly linear laws and the 205 laws from step 1 in the same table; the chosen setting once on the dense block 840,000-840,099 (grid-audit 9d3523c), which opt_run.py does not know yet.
Whatever comes out is reported. Adoption is the owner's decision.

**Independent of the base (added before any run):** every mark compares w = 1/2 with the present prior on the SAME search version, whichever is adopted when the runs start; no mark uses a stored number of a331ec8. The two limits between the steps are fixed numbers for either base: gain in error on the 200 family sets at least .013, hidden terms not down by more than 3. The re-ranked values quoted above are for a331ec8 and are context only.
