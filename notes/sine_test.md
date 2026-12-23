# Last test of the sine step: 240 new laws, and harm on mostly linear data
Approved by the owner on 23 December, 16:50 UTC (list of five decisions, put to them by the coordinating session; checked there by the auditor). Written before any draw.

## Rule in force from now on for choices among our own versions (owner, 23 December)
**Rule B: the 80% credible interval of the improvement lies above 0 AND the best estimate (posterior median) reaches the minimum amount**: 3 of 100 right answers; squared error max(.01, 10% of our gap to the leader). Posterior: `audit/posterior.py` with its sceptical prior, as before. Not backwards: 870,000-870,119 stays NOT ADOPTED. Sealed tests against rivals keep the strict rule with the 95% interval.

## What is compared
- Base: a331ec8. Candidate: a331ec8 + `audit/combined.patch` (search-additive be9cfad8, notes/combined.patch): infer.py cab4aa5ecc41b9ca, model.py afae3c7d00f2d774; applied by the auditor, hashes agree. **Frozen here.** Against the candidate of the first 120 laws (2afce91) it adds: each class is represented by its cheapest tree (also trees outside the grammar, so a raw eml(x, z) can be printed), a cache for the second start, each pair counted once in the scan. The switches in it (EML_OFF) must be unset; the driver stops otherwise.
- PySR with both picks beside them, on the laws only. No claim against PySR follows.
- **This is the third look at the sine step** (28 old laws: missed; 870,000-870,119: missed under the rule of that time). It is said wherever the result is reported. The 240 laws stand alone and are not pooled with the 120. It is the last look at this step.

## Data
- Laws: 870,120-870,359, generator unchanged, no law of the first 120 again. X and y are handed out with hashes; truths stay with the auditor until all rows are in.
- Harm: family.py, 811,500-811,699 (100 L, 90 M, 10 N), not seen by this candidate (it has seen 810,000-810,099). real-data runs a331ec8 on the sets with y > 0 among them for another question. The truths of these open seeds could be drawn by anybody; nobody does before the grading.

## Marks, all needed for "passed"
On the 240 laws, candidate against base:
1. right answers: rule B, amount 3 points;
2. squared error in range (capped at 1): rule B, amount max(.01, 10% of the base's gap to the leader among base, PySR, PySR's length pick); computed and committed before the candidate's rows are graded;
3. equations of more than 3 times the truth's size: at most a third of the base's number;
4. median time at most +10%.

No harm on the 200 family sets (limits of the coordinating session, 1 and 4 made strict by the auditor, 5 added by the auditor):
1. right terms: the whole 80% interval of the change lies above -3 points;
2. hidden mild terms: at most 3 of 100 detectable ones fewer (count; interval shown);
3. false symbolic terms: at most 3 more per 100 sets (count; interval shown);
4. median time at most +10 s;
5. squared error: the whole 80% interval of the rise lies below .01.

What the harm check can see: on 810,000-810,099 the candidate changed 3 of 100 equations. With so few changes the interval of mark 1 is about +-1 to 2 points.

"Passed" makes the candidate eligible. Adoption as the default, a merge and any sealed test need the owner's word.

## Runs
`audit/sine_drive.py` (from 4ddcb5d468174474; changed: the patch, the blocks, no PySR on the family sets, inputs may be negative there, BMS / SISSO++ / Operon taken out), `audit/sine_run.sh`, list of shards `notes/sine_shards.tsv`: only the run of the host named there counts. Laws in 48 shards of 5, family sets in 20 of 10.
Grading: `audit/sine_grade.py`, committed before any row. It uses the flat posterior for harm, because the sceptical one would pull harm towards 0. Tested before any row: the rows of the first 120 laws pass by rule B, as computed then by hand; the true equations of the 200 family sets come out right 200 of 200; 4% made wrong is refused.

## Handing out in parts (23 December, 19:20 UTC, before any fit)
Four parallel portions gave 49 repeated laws, drawn again in seed order; that takes longer than expected. So the data go out in two files: `laws240a`, 100 laws that can no longer change (870,120-870,251 without the redrawn ones), now; `laws240b`, the other 140, when the draw ends. Chosen by seed and state of the draw only, no law was looked at. This changes nothing in the test: 240 laws, one block, nothing is graded or opened before all rows of both files are in, and the join stops if a law of the first file differs from the final block. The family sets go first. Driver: accepts the two file names, nothing else changed. Shards of 5 laws (20 + 28) and of 10 family sets (20).

## PySR apart from our two versions (23 December, 19:30 UTC, no row existed)
The new hosts may not download Julia, which only PySR needs. So base and candidate run there as pairs, as planned (same host, same slot, one after the other), and PySR runs alone on hosts that already have the environment of the first 120 laws (Julia 1.13.5, SymbolicRegression 2.7.2, pinned manifest). The comparison that decides, candidate against base, is untouched. PySR enters only through the amount for the error and as a side column; its times are scaled to its own host. On the first 120 laws a second host gave the same number of right answers and the same error. Another Julia (1.13.4 from conda-forge, as in the real-data runs) was possible and not taken, to keep the version of the first 120 laws. Driver and script: this split, nothing else changed; marks and grader unchanged.
- 20:21 UTC: fam200 10/20 drifted twice on sine-5 and goes to runner-7; the .drift files don't count, nobody opened them. Shards 4-19 of laws240a, apart from 4, 6 and 8, went to runner-7 to runner-10 before any start.
- 20:24 UTC: fam200 14/20 drifted twice on sine-3 and goes to runner-7 as well.
- 21:46 UTC: laws240b 19/35 (pair) drifted twice on sine-6 and goes to runner-7 as well.
- **20:30 UTC: the draw is complete, 240 laws, none twice, none of the first 120 again.** File hashes: laws240a 1dd9b12bb3b80f2a, laws240b (the other 140) 4209315a000b6be4, both together d54c1581b424198a; truths (kept by the auditor) 550b391d3d77ffaf, full data f2deea876e1d7c39. The first redraw was cut off by a time limit after 90 minutes and done again with `audit/sine_redraw.py`: on three seeds the original function gives the same data bit for bit, and the seeds redrawn up to 870,251 are the same 32 as in the interrupted run. 61 seeds were redrawn (49 repeats, 12 collisions with redrawn laws).
- laws240b runs in 35 shards of 4 (no idle slot): base and candidate on ten hosts, PySR on synthesis, search-additive and the auditor's host.
