# Fresh block for the shares printed with "many small effects" (written 24 December, before dense6.patch and before any fit)
The numbers of dense6.patch are estimated on 300 sets (810,000-810,199, 840,000-840,099). This block asks whether they hold on sets they were not made from. Development data, no sealed range, no adoption follows.

**Data:** 812,000-812,199 (a short law, `audit/family.py`) and 840,100-840,199 (many small effects, `audit/family_dense.py`). Never used, never reserved: searched on all readable branches, except the sealed holdout branches. For them the ranges of open seeds grew by exactly these; 300 old sets are identical byte for byte. The generators are open, so anybody could draw them: nobody does before the rows are in.
**Fits:** both scales (y as drawn; y -> exp((y - mean) / sd)), w = 1/2, 120 reference seconds, 600 fits, code by hash: a331ec8 + main_next.patch + dense6.patch. `audit/shares_run.sh`, 4 parts of 150, about 2 h each on a host of the kind used for log_half.sh. The two constants of the code are entered when dense6.patch exists and the auditor has read it; nothing else changes after this commit.

**Rule.** Share above a lead t = D / (D + E), D = part of the 100 dense sets with a lead above t, E = the same of the 200 short-law sets (1 : 1), as in notes/together.md.
**MARK: above 5, 10 and 20 nats, on both scales, the share found is at least the printed one minus .05.** All six, best estimate. Too low a printed number is no failure, it only undersells.
- Why the best estimate and not the whole 80% interval: with 300 sets the interval is about +-.03 to .04 wide. Asking its lower end to stay above the limit would fail honest numbers in about 8 of 10 blocks. With the best estimate, by simulation (shares as measured on the normal scale, both scales equally bad and independent, which is the hard case): honest numbers pass in 82%, with 1.5 times as many false leads as assumed 27%, with twice as many 3%.
- The interval, and whether all of it lies above the limit, is printed beside it. "Met" means: no sign that the printed numbers are too high by more than .05. It does not prove them to .05.

**If the mark is met:** the printed numbers stay as they are. They are not raised, even if the block gives higher ones.
**If it fails at any of the six:** ALL printed shares are replaced by those of this block (lower of the two scales, rounded down, at most .95; a lead passed by fewer than 20 of the 300 sets on a scale takes the number of the next lower lead), also the ones that held. No second block to rescue the old numbers. The report says "first numbers failed".
**The count "a short law gave this answer too":** in both cases the higher of the two blocks, for each scale.
Leads above 0, 30 and 50 are reported without a mark. Also described: error of the winner against the equation, by kind of set.

**Grading:** `audit/shares_grade.py`, once, by the auditor, only with all 600 rows; every lead is computed again with own code. Tested before on open rows: passes where the numbers are right, fails when they are raised by .12.
