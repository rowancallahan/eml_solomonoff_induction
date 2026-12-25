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

## Result (23 December, 22:10 UTC): NOT PASSED, by one mark
All 130 shards in, none missing or double, one code per version, no speed change over 20% in a counted shard. Amount for the error (.01) committed in 902a499 before the candidate was graded. Not pooled with the first 120 laws. Third and last look at this step.

| 240 new laws | base a331ec8 | candidate | PySR | PySR, length pick |
|---|---|---|---|---|
| right | 137 | 155 | 155 | 168 |
| squared error in range | .0230 | .0114 | .0156 | .0093 |
| overlong equations | 11 | 4 | 0 | 0 |
| median s | 74.3 | 66.5 | 120.6 | 120.6 |

| mark | found | needed | |
|---|---|---|---|
| 1 right | +6.6 points, 80% interval +4.8 to +8.7 | above 0, estimate at least 3 | met |
| 2 squared error | .011, 80% interval .007 to .016 | above 0, estimate at least .010 | met, barely above the amount |
| 3 overlong | 4 | at most 11/3, so 3 | **missed by one equation** |
| 4 median time | -10% | at most +10% | met |

The mark was written before the draw and is not changed now. So the candidate is not eligible by this test; anything else is the owner's decision and would be an exception to the written rule.

No harm on the 200 mostly linear sets: all five limits met. Right 135 and 135, hidden small terms 85 and 85 of 135, false symbolic terms 20 and 21, squared error .2017 and .1972, median 8.4 and 10.0 s.
There 195 of 200 equations are identical; one set becomes right (811,579), one wrong (811,683). The lower error there is one set (811,579).

What it rests on:
- 18 laws right only with the candidate, none only with the base; 175 of 240 equations identical.
- Only on laws with sin or cos (113): right 55 -> 72, error .0467 -> .0221. On the other 127: 82 -> 83, .0020 -> .0019.
- The error gain without its 1, 2, 3 largest laws: .0095, .0075, .0059. So mark 2 hangs on single laws; mark 1 does not.
- Overlong in the candidate: 870183, 870241, 870324, 870336. Three were overlong in the base too, 870324 is new; none of the four is right in either version. (870188, 870307 and 870316 are wrong as well, but under the limit.)
- Against PySR (side column, no claim): right 0.0 points [-5.9, +5.9]; length pick -5.4 [-11.5, +0.7]; errors open. PySR alone ran on other hosts and with 120 s.
Files: results/sine240_*, all rows in results/sine_rows/rows.tar.gz.

### The four overlong equations: prior or search? (asked by the coordinating session; describes, changes no mark)
`audit/overlong_score.py`: each equation scored in the candidate's own model, constants refitted, no search. Log posterior in nats:

| law | truth | printed | truth ahead by | shortened: best after dropping one term |
|---|---|---|---|---|
| 870183 | 159 | -57 | 216 | -65, within 10 nats |
| 870241 | 276 | 234 | 42 | 211 |
| 870324 | 338 | -193 | 531 | -190, higher than the printed one |
| 870336 | 368 | 243 | 125 | 186 |

**Search, not prior, in all four:** the model prefers the true equation by 42 to 531 nats and did not find it. The prior already charges the long ones 47 to 107 nats, the truths 21 to 30. Shortening by terms gives nothing within 10 nats on two of the four. Limit: only versions with terms dropped one by one were tried; what the search itself had seen was not stored.

## Decision of the owner (23 December, 23:26 UTC): ADOPTED AS AN EXCEPTION
Asked by the coordinating session "Can I make both the new version and the 50% prior our defaults?", with the missed limit and the weak points named; answer typed by the owner: "Sure you can make those our defaults". Read by the auditor in that chat.

1. **The candidate of this test becomes the default although it did NOT pass.** Exception to the written rule: mark 3 missed (4 overlong equations, 3 allowed), at the third look at this step. The result above stays "not passed"; the marks are unchanged, and this is no precedent for later tests.
2. **w = 1/2, the 50% prior on plain linear terms, becomes the default, adjustable.** It passed its five marks (`notes/w_final_check.md`).

Reservations of the auditor, to be repeated wherever the version is described:
- Candidate: the gain in error rests on few laws (without the two largest .0075, under the amount), and all of the gain is on laws with sin or cos.
- w = 1/2: the gain in error rests on few sets (without the three largest the 80% interval includes 0); right answers open; **nearly linear laws get worse, 65 -> 60 right of 96.**
- The two together have had no final test, only open development data (step 1b, 296 sets).

Not covered by this yes: merging into graph-v2, a freeze, any sealed test, "many small effects", the near-tie note.

## Afterwards (24 December, 04:15 UTC): a defect that this test could not show
search-additive 083ecde: with many rows the scan's start replaces a better one and uses the time; on VaSST's 90 raw equation sets the new defaults get 62 right, a331ec8 78. The result above is unchanged, but it holds for the sizes tested only: 300 rows for the laws, 50 to 498 for the harm sets. "No harm" was written without that limit; read it with it. A repair and its test (1,800 rows, harm at 300) are being written by search-additive. The owner decided on the default without knowing this.

**Truths opened (24 December, 04:20 UTC), asked for by search-additive for the test of the repair:** data_new_laws/laws240_truths.json (550b391d3d77ffaf) and laws240_full.npz (f2deea876e1d7c39), the hashes published before the grading. The 240 laws are development data from now on and cannot confirm anything about a version chosen with them. For a comparison of the repair with main-next at 300 rows they are, if anything, unfavourable to the repair: main-next was adopted because of its result on them.

## Test of the repair (search-additive 2ab0893): GO of the auditor, 24 December, before any counted fit
Patch 313b22381d6a5906 (one line of peel: the chains' state is kept, the scan's sum is one more start, improved last); rules notes/start_fix.md dd8e84223003fd2f, driver 6f96f7129c02ad2b, grader 8bb5431351566771, runner 9f416a0c41d98656, sets fdc40f56b2d186b8.
Checked: patch and difference read; choice of the 200 + 200 + 400 sets by the rule; the redrawn data against the laws (noise sd .90 to 1.11 of the stated one, no input of the old draw); family sets by hash (10 of them drawn again); marks in the grader against the rules; its self-test and a dry run on this host (11 of 11 fits, among them y <= 0).
Found before the start: the first driver ended every fit with some y <= 0 as a crash, in all versions (about 700 of 1,200 fits). Repaired; driver and grader now stop on that.
Measured on six laws outside the test: computing the scan only after the other starts is not better. On 4 of 6 laws the first start alone uses all the time left, in a331ec8 too.
To be read with the result: an equally good repair passes the whole test in 28 to 89% of cases, depending on how many answers change; one start more costs time, so mark 3d (median time +10%) can fail on its own, and then the report must say that it was only time.
The auditor recounts the grading from the raw rows.

## Result of the repair's test (search-additive d2142fc4), recounted by the auditor: NOT PASSED, no difference in the numbers
Graded again from the raw rows: report, graded rows and side analysis identical; all 40 parts equal the files on the hosts that count, no part has a second complete version to choose from. Own sums: `audit/start_check.py`.

| 200 laws at 1,800 rows, right | a331ec8 | main-next | repaired |
|---|---|---|---|
| as graded (over 125 s = failure) | 130 | 131 | 131 |
| overruns forgiven | 133 | 138 | 131 |
| the 187 laws where no version overran | 124 | 129 | 123 |

- **Mark 2 missed: 5 of 13 lost laws right again, 0 more in all.** All 5 are laws where main-next was only late.
- **The side analysis holds, also without its weak point** (forgiving gives the late version more time): on the 187 laws without any overrun the repair wins none and loses 6 to main-next, -3.0 points [-5.0, -1.6] (80%). On 5 of the 6 the scan's sum was never begun.
- The lower error of the repair (.024 against .054) is overruns only: .0150 against .0146 on the 187 laws.
- The auditor agrees with search-additive: **do not adopt start_fix.patch.** The auditor had read the patch and given the go; the test did its work.

**What this changes in the picture of main-next.** "a331ec8 is the safer version above about 500 rows" (auditor, 24 December) was too strong: on these 200 laws main-next shows no loss at 1,800 rows, +0.5 points [-2.8, +3.8] as graded. By kind, on the 187 laws, found after the result: with sin / cos 29 -> 35 of 67, the others 95 -> 94 of 120. The scan was developed on this block of laws, which favours main-next. The losses on VaSST's equations (78 -> 62 of 90) remain: large laws, where the search runs out of time, and 3 where the prior w = 1/2 prefers the wrong equation. The real problem is time, in both versions; that is a separate step with its own test on unused laws.
- For later tests: count overruns apart from wrong equations, fixed before the run.

## Closed block for the test of the time patch, drawn 24 December, 13:32 UTC
`data_new_laws/time200.npz`: 200 laws, X and y only, 1,800 rows; the small version is the first 300 rows. Hashes of file, truths and every set, also of the first 300 rows, in time200_sha256.json. Script audit/time_draw.py, committed before the draw. Truths and test points are with the auditor until all rows of the test are in. Checked with own code against the laws: noise as stated, test points right. No law was looked at.
Mix chosen as in the repair's test (140 with 3-4 inputs, 60 with 1-2): not an average over the generator. The two sizes share rows: they are graded apart.

### Draft of the time patch and its marks (search-additive b00c914), read before any fit of the test, 24 December
Marks accepted with five additions (claim if only late answers get fewer; reading of VaSST's sets, interval by law; crashed fits; a331ec8 at 300 rows reported). Two defects found in both variants, reproduced with audit/time_check.py:
1. Crash if the deadline passes while the search is being set up (a start that was never scored). main-next does not have it.
2. A scan cut after its part of the time is remembered as finished and never taken up again. In the last test the scan took more than that part in 55 of 200 fits.
The patch is to be repaired and the choice between its variants run again before the test.

### Repaired draft (search-additive e15b757d): confirmed for the development runs, 24 December
Both defects are gone (audit/time_check.py passes on A 83c87a549987 and B d7e04f0f7230; a cut scan taken up again reaches the full score). Diff against main-next and the grader read. A climb cut without gain ends the rounds of that peel: left as it is; on 6 open laws at 1,800 rows every fit still used its whole limit, A and B with equal scores. To be counted in the development rows. For the freeze the chosen variant becomes a constant, not an environment variable. The closed laws stay closed until the frozen commit is read.

### Development of the time patch (search-additive 7b367317): stopped by its own rule, 24 December
A and B 128 of 200 right with late answers as failures, main-next 131: no test. Cause found there: Model.build, which prepares the second chains, hardly looks at the clock; the auditor had read this function's first check and not asked about the rest. Next is a repair C, only that check, with its own marks. The closed 200 laws (time200) stay closed for it.

### Rows from the rented machines (fluid-rows 7e67689), recounted by the auditor, 24 December
**VaSST's 90 raw sets, 1,800 rows, second run, other machines (270 rows, no drift; report, no mark):**
| right and in time (208 s) | a331ec8 | main-next | with start_fix (not adopted) |
|---|---|---|---|
| this run | 79 | 69 | 75 (77 ignoring the clock) |
| first run (mild-symbolic) | 78 | 62 | - |
| of these FCE, 15 sets, ignoring the clock | 15 | 8 | 15 |

- The loss of main-next is confirmed, but its size moves with the machine: 10 and 16 sets. By law (6 laws, 80%): -11 points [-20, -3]. Only 3 answers of main-next are late here, so it is mostly **not** a matter of late answers.
- It sits in one law, FCE (15 -> 8), where start_fix cures it, and in CL (15 -> 12), where the prior w = 1/2 prefers a wrong equation. start_fix stays rejected: on the 200 broader laws it lost 7 to main-next and won none. A time check in Model.build (repair C) is not aimed at either loss, so the stated limit for large laws with many rows will probably remain.

**GPU pilot, 20 open laws, found = score at least the truth's - 1:** our search 6 (once or with restarts, 600 s), random trees from our prior on a GPU 10, the same on one CPU core 6 (development run, other version of the script), soft trees 0. Same counts as reported. Only the GPU: 6 laws (5 of them with sin / cos); only our search: 2. 14 of the 20 laws were chosen because our search had missed them, so this is a reason for a test on fresh laws and no more.

### Repair C of the time limit and its marks (search-additive c3f30d2c), read before any fit: confirmed, 24 December
Patch time_C.patch on main_next2.patch (synthesis 28a78f67, patch hash 54470d42d32ed952 as confirmed): infer.py 5e8f56a09b37, rebuilt here with the same hash. The second preparation of the chains (Model.build) now stops at the deadline; of the states found by peel only the best are adopted after it.
- Own test, audit/build_cut.py: the deadline put at up to five moments inside the second preparation, 4 data sets with 1,800 rows and 2 to 14 inputs. The preparation takes 37 to 86 s here (4 at once); of 19 cut fits 18 ended at most .3 s after the deadline, one 1.0 s (4 inputs), with a finite answer equal to its own score and not worse than before. An interrupted preparation leaves new weights beside the old pool; nothing uses them afterwards, since no chain moves after the deadline.
- Their checks build and adopt: fail on main_next2, pass with C. The grader's own test passes. The 87 sets "at the limit" are exactly those over 98% of the limit in the raw rows of the last test (50 of 200, 37 of 400).
- Marks accepted: late answers at most half as many with the whole 80% interval below 0; no harm by both readings at 1,800 rows; the 87 sets. Leaving out the other 513 sets is right: before the deadline both versions run the same code. Fewer than 3 late answers of the default = not testable, reported as that.
- Beside the marks, asked for: answers over 103% of the limit and the longest, both versions; how many of the 87 reach the limit this time.
- The 300-row version of time200 is not used. Its laws count as opened with the 1,800-row version.
- Claim if passed: "answers in time more often". VaSST's loss is not touched by it.

### Test of repair C: rows complete, truths released, 25 December, 04:06 UTC
774 of 774 rows, none twice, no crash, all from the frozen code (next 91cc316f8815fce8, rep 5e8f56a09b370a60), driver as frozen, speed drift of every counting part at most 19% (limit 20%). Parts 0 .. 19 joined in this order: sha256 63e25929c059b092, fixed before the truths went out. Six drifted runs of 5 parts do not count (0, 9 twice, 14, 16, 19); the auditor did not open them. The files released are those whose hashes were published on 24 December (truths 123a23fdfeca0423, full 46a4e53f7302c399). The 200 laws are open from now on: development data.

### RESULT of repair C (search-additive 060382d8), recounted by the auditor, 25 December: PASSED
Graded again from the auditor's own copy of the 774 rows (63e25929c059b092): report and graded rows identical; grader and driver as frozen.

| 200 fresh laws, 1,800 rows | a331ec8 | main_next2 | repaired |
|---|---|---|---|
| late answers | 10 | 5 | 0 |
| right, late = failure | 124 | 133 | 133 |
| right by the equation alone | 126 | 135 | 133 |
| error, late = failure / equation alone | .066 / .019 | .031 / .0068 | .0068 / .0068 |

- All marks met. The claim is only: answers in time more often (5 of 200 late before, none now; change 80% [-4.1, -1.1] points).
- **The two laws lost by the equation alone (870,915, 871,066) are not the patch's doing.** At equal conditions both versions give the same answer (search-additive 05fb0ee7, the test's seed, one quiet host, three times each): 870,915 right 3 of 3 in both, 871,066 wrong 3 of 3 in both, and both right without a limit. In the test one of the two versions ran a little slower on each.
- **Correction of the auditor's own rerun:** it said that neither version finds either law at any limit from 120 to 400 s, and that the default "was lucky". The runs used random seed 0, the test uses the number of the law as seed. Tried with nothing else changed, no limit, normal noise: seed 0 misses both laws (log posterior 1,561.2 and -177.9), the test's seed finds both (1,588.1 and -172.5). Not the cause: grading, library versions, limit. For the comparison of the versions the conclusion is the same.
- **What it shows beside that:** on these two laws the answer depends on the random seed even with unlimited time; the search stops at an equation 5 to 27 nats worse. Two laws picked for being unstable say nothing about how often that happens.
- **Side result, no mark: on 200 fresh laws the new default does better than a331ec8 at 1,800 rows**, 133 against 124 right (80% [+0.8, +8.3] points), by the equation 133 against 126 ([-0.2, +7.2]); error lower by both readings. These are the first fresh laws of this size, so this is better evidence than the block on which the scan was developed (131 against 130). VaSST's FCE equations remain the known exception.
- Adoption is the owner's decision.

### Decision of the owner, 25 December, after 07:00 UTC: repair C is part of the default
Asked in the auditor's chat: "Should the clock fix become part of your default version?" Typed answer: "Adopt clock fix". The question was put with the result of the test (late answers 5 -> 0 of 200, right 133 -> 133, 135 -> 133 by the equation alone) and the correction on the two lost laws. It covers time_C.patch (search-additive c3f30d2c) on main_next2.patch: infer.py 5e8f56a09b37, model.py and bench_unified.py unchanged. It does not cover a merge into graph-v2, the freeze or any sealed test.
In the coordinating session's chat the owner typed at 07:01:20 UTC: "yes, add the clock fix and the not settled note" (read there by the auditor). So the near-tie note (near.py, odds up to 3 to 1, notes/near_ties.md on synthesis; confirmed as a warning on 841,000-841,623, see family_plan.md) also goes into the default output. Both come in notes/main_next3.patch. The rates of the note (speaks on 59% of the wrong, 10% of the right equations) were measured with the combined candidate at the OLD prior share, not with this version.

### How often the random seed decides (synthesis 8b274d54), recounted by the auditor, 25 December: description, no mark
240 fits of the default with repair C on 60 open laws drawn blindly; graded again from the auditor's copy of the rows (798a841151163fb6): report and graded rows identical.
- Right of 60: seeds 0 / 1 / 2 44 / 43 / 44; best of three by log posterior 44; seed 0 with three times the limit 46. Another equation between seeds on 6 laws, a different right / wrong on 1. Where the clock had no say: 1 of 30 laws.
- **No reason for several seeds, none against freezing.** The two laws that started the question had been noticed because they change; among laws drawn blindly that is rare.
- 870,964, the one law where the seed decides: the grade is right. Seed 1 found x1^2 exp(-.0004 x3) / x3 in place of x1^2 / x3: a superfluous factor that hardly changes a value (same error, 8.5 nats lower), so overlong, not another law.
- More time found 870,821 and 870,937, both missed by all three seeds. Two laws of 60 (both among the 30 with 1,800 rows): that says the limit matters there, not how much.
- The intervals of these comparisons rest on 1 or 2 laws each and look surer than they are; said in the note of synthesis too.

## main_next3.patch (synthesis 9d07fcbd, sha256 cddf69f06966f71e) read by the auditor, 25 December: confirmed
One patch against a331ec8. Rebuilt: main_next2.patch + time_C.patch gives infer.py 5e8f56a09b370a60 and model.py 7bf5d9371f612b32, byte for byte the tested code; beyond that only near.py (new, f6c3188fc3f7f7c3) and the output in bench_unified.py (693ac486db63446d). All four joined: 920c437e017543ed.
- near.py read against the confirmed file (f56e1224a93978b4): rule, limits, ranking and wording the same. `exact` repeats the loop of Model.score step for step (same starts, same choice of the best) and adds the start from the constants found, as before. Correlations: a constant input gives 0 instead of "not a number", both mean "no candidate". The assert that is gone could only end a finished fit with an error.
- Own test, audit/next3_check.py, sets of other kinds than those of synthesis, no limit: 32 different sets, answer, constants, evidence and number of states equal to the last digit in both versions; the lines equal to those of the confirmed file in all 32 (most of them with lines, on purpose: noisy and exact copies of inputs); the note leaves the model as it was; with the clock running out at 12 random moments each, it never invents a line and ends within .01 s.
- The rates of the note (59% / 10%) are not those of this version; synthesis measures them again as a description.
- Driver for the sealed tests: audit/family_drive_next3.patch (family_drive.py e5a20f5939f5bb97, on synthesis 76d9e00). It now also checks files the patch ADDS (near.py), which the version before did not. Trial on dev_00 and the breadth debug set: running. No sealed set opened.
