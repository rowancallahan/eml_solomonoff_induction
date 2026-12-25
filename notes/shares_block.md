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

## Entered 24 December, 08:32 UTC, before any row was read by anybody
The coordinating session runs the block now on a machine of the owner (fluid.sh), because that account is open for a short time only. Differences from the text above:
1. **Code:** a331ec8 + main_next.patch (synthesis 2795a7f) + start_fix.patch (search-additive 2ab0893, 313b22381d6a5906) + dense6.patch (9393cd4e0de4bc4c). infer.py + model.py + bench_unified.py: 2cc6e707095eb2d7, built again by the auditor from the four commits, the same hash; in the search only the one line of the repair differs from main-next. Printed shares under test: .84 / .90 / .92 above 5 / 10 / 20 nats.
2. **The repair has no verdict yet.** If the version finally adopted has another infer.py or model.py, the rows are deleted UNREAD and the block is run again with that version. That decision may not depend on these rows.
3. **Parts** K/38 of each scale instead of K/2; together they are the 300 sets once each. Every part has its own host factor, 3 fits side by side.
4. The two constants were read by the auditor after the start, not before it as written. No consequence: they agree.
shares_fit.py (9929d3f51f9e0f5b), the generators (0a6539901c34274e), rule, mark, grader and what follows from them are unchanged. The rows are graded once, by the auditor, after the verdict on the repair.

## 24 December, 12:00 UTC: the rows of the run on fluid.sh do not count
The repair they were run with did not pass and is not adopted. By condition 2 above they are deleted unread, and the block runs again with the version that is adopted (infer.py and model.py of main-next, or a later one). No row was opened by the auditor.

## Second run, entered 24 December, 11:58 UTC, before any fit of it
**Code:** main-next, the owner's default, because the repair is not adopted: a331ec8 + main_next.patch (synthesis 2795a7f) + dense6.patch (real-data 5bc2dc2d), infer.py + model.py + bench_unified.py 186b7737a616e6ad, pinned in audit/shares_run.sh.
**The same 300 sets.** Their rows from the run with the repaired code were deleted unread by the coordinating session; it says that a copy lies in a backup file sent to the owner and that nobody opened it. The auditor has seen no row. So the sets are still fresh for this purpose; the copy is not to be opened before the grading, and not to be used after it.
**Two fits side by side** instead of three (memory of the hosts), 4 parts K/2 per scale as first written. Everything else unchanged: shares_fit.py, generators, rule, mark, grader.
If another version is frozen later, with another infer.py or model.py, these shares belong to the older one, and it is decided then, openly, whether the block has to run again.

## Result, 24 December, graded once by the auditor: MARK MET, narrowly on the log scale
600 of 600 rows, code 186b7737a616e6ad, rows at shares-1 8f910cb, shares-2 5915907, shares-3 223c5ff, shares-4 9c09158 (its last 3 fits after a restart, with their own host factor). All 600 leads computed again with own code, same to 2e-12.

| lead above | printed | normal scale | log scale | mark (at least printed - .05) |
|---|---|---|---|---|
| 5 | .84 | .84 [.80, .88] | .80 [.75, .84] | met, met |
| 10 | .90 | .90 [.85, .93] | .85 [.80, .89] | met, **met by .001** |
| 20 | .92 | .94 [.89, .97] | .91 [.85, .95] | met, met |
| 0 (no mark) | .79 | .78 [.74, .81] | .75 [.71, .78] | |
| 30 (no mark) | .93 | 1.00 [.97, 1.00] | .93 [.87, .97] | |
| 50 (no mark) | .93 | 1.00 [.95, 1.00] | .96 [.88, .99] | |

- **By the rule the printed shares stay.** One more short law with a lead above 10 on the log scale (14 instead of 13 of 200) would have failed the mark. So the numbers held on the normal scale; on the log scale they are probably a few points too high for leads below 20. The whole interval lies above the limit in 2 of the 6.
- **The count changes, by the rule (the higher of the two blocks): 38 of 200 (normal) and 46 of 200 (ln y)** instead of 36 and 39.
- Error of the answer with the lead followed against the equation always taken (capped at 1, mean, 80%): many small effects .50 -> .37 (normal), .53 -> .39 (log); short laws .130 -> .122 and .167 -> .145. No kind of set loses.
- Not covered: other mixtures than 1 : 1, real data, another version of the search.

**dense7.patch (real-data c6581ab4, sha256 41a9b366e6583601), read 24 December:** the text after this block. Rebuilt by the auditor: against dense6.patch only two lines of bench_unified.py differ (counts 38 and 46, "about", the comment); infer.py and model.py byte for byte those of this block, so nothing has to be fitted again. infer.py + model.py + bench_unified.py: 0864bf190183a5ee. Also applies on both variants of the time patch as they stand. Whether the line is printed is the owner's decision.

**Replaced by the version of real-data bbc55adf (sha256 1e1c382559b50497), read 24 December:** one more line of text, odds as plain numbers ("about 130 : 1"). infer.py and model.py unchanged; infer.py + model.py + bench_unified.py: 430006b96802cee1. Sentences printed for 9 leads on both scales and read.

## Decision of the owner, 24 December, 18:27 UTC: the line goes into the default output
Asked by the coordinating session: "Should I add the 'many small effects' message to the default output?" (first of two questions); typed answer: "Yes and yes, I'm up". Read by the auditor in that chat. It covers dense7.patch (real-data bbc55adf, 1e1c382559b50497). It does not cover a merge into graph-v2, the freeze, or any sealed test. Synthesis writes it as notes/main_next2.patch; the auditor reads that before it is used. Still to go in with it: the half sentence that the share counts, not the odds.

## main_next2.patch (synthesis acc9ad89, sha256 54470d42d32ed952) read by the auditor, 24 December: confirmed
One patch against a331ec8. Rebuilt: main_next.patch + dense7.patch + two lines of Linear.fit (evidence of all inputs by a thin SVD) + text and a command in bench_unified.py. infer.py + model.py dd5bcb2f4e6e0a1d, with bench_unified.py b8cd2d08fce599f9. The search code is that of main-next, line by line.
- SVD: right by the mathematics, and against an own calculation (log determinant of the full N x N covariance) within 1e-12 in 7 cases: p < N, p = N - 1, p = N, p > N, constant and equal columns, no noise, weak effects.
- **The shares block stands for this code.** The lead was computed again with the new code on all 600 rows of the block: largest change 3e-11, the lead closest to a threshold is .011 away. So not one count changes, and the block need not run again.
- The command prints the right text for normal, lognormal and Poisson data; linear_only gives the equation alone.
- It is the new default on paper only: no merge, no freeze.

## Rates of the near-tie note with main_next3 (synthesis, notes/near_ties.md), recounted 25 December
148 laws of 841,000, open, not fresh: the note speaks on 36 of 58 equations that are not right (62%, 80% 54 to 70) and on 6 of 88 right ones (7%, 4 to 11); before, with the old prior share: 35 of 59 and 9 of 87. Counted again from the raw notes, the grades taken as given. So the change of version did not break the note; no new confirmation. Silence remains no assurance (22 of 58 wrong ones carry no line).
