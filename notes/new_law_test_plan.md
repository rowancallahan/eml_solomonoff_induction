# Plan: fair test on new laws with a linear term

# RESULT (23 December, 03:30 UTC, graded once)
360 random laws with an added linear term, 5% noise, N = 300, 1-4 inputs; 120 reference seconds; 1,800 of 1,800 runs ok. Full table: audit/new_law_result.txt; rows: results/new_law_grades.jsonl; truths: data_new_laws/block_truths.json.

**Ours (a331ec8e) is BEHIND PySR and BEHIND Operon on the main number, ahead of BMS and SISSO++. It is not the best method on this test.**

| arm | squared error in range (MAIN) | ours minus it, 95% interval, p | right of 360 | right: wins:losses, p | squared error, extrapolation |
|---|---|---|---|---|---|
| ours | 0.0220 | | 221 | | 0.145 |
| PySR default | 0.0065 | +0.0155 [+0.007, +0.025], .0003 BEHIND | 246 | 31:56, .010 BEHIND | 0.116 level |
| pysr_pick | 0.0078 | +0.0142 [+0.004, +0.025], .006 BEHIND | 266 | 22:67, 2e-6 BEHIND | 0.090 BEHIND |
| Operon declared | 0.0134 | +0.0086 [+0.003, +0.016], .006 BEHIND | 220 | 47:46, 1 level | 0.097 BEHIND |
| Operon default | 0.1065 | -0.084, 1e-5 ahead | 116 | 119:14 ahead | 0.315 ahead |
| BMS | 0.0698 | -0.048, 1e-5 ahead | 58 | 166:3 ahead | 0.391 ahead |
| SISSO++ | 0.0472 | -0.025, 1e-5 ahead | 33 | 192:4 ahead | 0.425 ahead |

Absolute errors give the same picture. 63 laws are right for no arm.

**Exploratory, after the result (audit/new_law_side.py; not a test):**
- The loss is in laws with sin or cos (155): right 67 against 100 (PySR), 105 (pysr_pick), 93 (Operon). On the 205 others: 154 against 146, 161, 127; squared error level with or below all three (-0.0009 v PySR, p 2e-5).
- All 17 laws where our error exceeds 0.1 contain sin or cos; on 11 of them our search stopped by itself within 10 s of its 120. Of the 13 laws where it stopped that early, 1 is right.
- The void double runs (shards 51, 54, 58) give the same number right for every arm.

**Footnote, overlap with development laws used after the list of 416** (audit/new_law_overlap.py): 9 of the 360 have the form of one, ignoring constants and the order of inputs. Three are the same including the linear term (850060, 850199, 850318), six only without it (850092, 850105, 850114, 850141, 850233, 850240). Without these nine the main number is unchanged (all three "behind"). Counted over 1,138 stored truth texts, seeds 700,000-799,999; 120 of them could not be read, 224 have more inputs than any new law, and some development files (core_linear, joint / snapshot runs) store no truth, so 9 is a lower bound.
The void runs of shards 64 (srbench) and 68 (trig-operon) agree as well: over 51, 54, 58, 64 and 68 every arm has the same number right, except the declared pick of Operon, one more in the void runs.

**Limits:** every law has the added linear term, which our factor screen was designed for, and ours still loses. Seeds 850,000-850,359 are used up: any later version needs a new block. Reading of 3 rows was settled after the data and before any grade (run log).


## Amendment of 22 December, before the draw. Where it differs from the text below, this section holds
The owner approved the final version, its freeze and one run on these 360 laws (22 December, 18:48 UTC). VAL and the sealed holdouts are not covered.
- **Headline wording:** "random laws with an added linear term, 5% noise, N = 300, 1-4 inputs". The linear term is the structure our factor screen was designed for, so this is not a test on new laws in general.
- **Main measure CHANGED before the draw:** relative squared error in range against the noiseless law, capped at 1. Until today it was right answers. Reason: the owner's standing order is squared error first. On the development grid our right answers look better than our squared error, so the change does not favour us.
- **Second:** squared error in extrapolation, right answers (audit grade and limit guard), absolute error in and out of range.
- **Test:** two-sided sign-flip test over laws on the paired differences (100,000 random flips, seed 0; exact for right answers), p < 0.05; 95% bootstrap interval beside it. Ahead of PySR or Operon only if ahead of both of its picks; behind if behind either one. "Best" only if ahead of all four packages.
- **Methods:** ours = the reported equation of the frozen version, constant term optional; PySR default and length pick; Operon default (MDL at sd 1) and declared pick (MDL at the estimated sd); BMS; SISSO++ with the operators of the grid, sin and cos included.
- **Time, the same for all:** 120 reference seconds of search; more than 125 in total = failure. Start-up and compiling are outside and reported.
- **Failure** (crash of the method, timeout, no or invalid equation) = not right and error 1. Only a dead host, a missing row or status "oom_host" (killed by the machine, not by the 8 GB limit) is rerun, same seed, any method alike.
- **Split by law:** each host runs all five methods on its own laws. Host factor before and after each shard; if they differ by more than 20%, the shard is rerun for all methods, before any grading.
- **Shards** (entered 22 December, 20:50 UTC, during the draw, before any data existed): 72 shards of 5 laws (every 72nd seed), because host speed moved by up to 22% within the longer dry runs. A shard that drifts by more than 20% twice on one host moves to another host, again with all five methods. The first run of a shard within the 20% counts; every .drift file is pushed, kept and named in the report.
- **Files:** hosts get X and y only (`audit/new_law_run.py export`) with sha256 per data set. The generator's file also holds the noiseless targets and the truths; it stays in the grader's container and is not pushed in any form before all methods are complete. If it is lost, it is drawn again and must give the published hashes.
- **Grading:** `audit/new_law_run.py grade`, once, only when all 5 x 360 rows are there; it refuses an incomplete set, mixed code versions and a drifting host.
- **Same equation:** every row carries the training error of the package's own prediction; the printed equation must reproduce it (1%), otherwise grading stops until the cause is settled, for any method alike.
- **SISSO++:** main fit and cross-validation both count towards the time. **Memory:** 8 GB resident per process tree, every method.
- **BMS with 3 inputs:** the package's only prior for 3 inputs allows 3 constants. Checked before the freeze whether this holds it back (rule fixed first, audit/bms_np8.py): with 8 constants 12 of 30 right on fair_term's 3-input cases, with 3 constants 14 (3:5, p .63). So the setting stays.
- **Accepted differences:** our search uses .92 x 120 s, the rivals 120. SISSO++'s worker cannot fall back to a smaller space with 3 or more inputs; it matters only if the full space runs out of time or memory (0.17 GB, up to 16 s at N = 300), and would be reported as an adapter fault, not a failure of the package.
- **Overlap:** the list of 416 known laws ends this morning; laws used in development since then are not in it. No law is removed after the draw; overlaps by form are counted and reported.
- **Dry run:** `data_new_laws/dry.npz`, 8 old fair_term data sets in the same format. No method runs on the debug block.

| frozen before the draw | hash |
|---|---|
| ours | a331ec8e55416e81169177b7ee5ca248ddc38194, branch search-additive; model.py 223c3c20892c515e, infer.py 04326360eb2dd39d, graph_eml.py 9deecc6118885a7a, bench_unified.py 5c36ddb8ea530d35, bench_suites.py 8d68c6e85a908044 (sha256 checked) |
| PySR 2.7.3 | driver commit 656966a3dd016d9c3fb3ea99d4289abbabe91eae; SymbolicRegression 2.7.2, Julia 1.13.5, Manifest sha 9389ee2154e93a8e |
| Operon, pyoperon 0.6.2 | driver commit 7a6c50a83d36558cf1af1452b605bffcb5f5ae1b |
| BMS, clone 315b2d05af406e55 | driver commit 0a840d228e24ff02333365697662ccecdfb0c66c; constants for 1-4 inputs: 10, 10, 3, 8 (the package's own priors); seed 0 always; fac = gamma(a + 1) |
| SISSO++ 1.2.6 | bd3128217ec2, branch grid-sisso-sindy-autofeat (notes/sisso_frozen.md) |
| driver | synthesis 37ad88a6344c0a0c11a7bac494eed18b6d049bbd, sha256 ad0d5b1f945c16ab (against the dry run's ab1ff29c: no equations in the log, a status "adapter fault" for SISSO++, one comment; checked by diff); Python 3.13.18, numpy 2.5.3, scipy 1.18.1, sympy 1.14.0, pandas 3.0.5; SISSO++ in its own environment |
| dry run clean, its rows read by the grader | yes: synthesis 21f3ef85, 40 of 40 ok, every printed equation reproduces its package's training error, all 7 arms read (`new_law_run.py read`); host factor 1.57 -> 1.80 |
| audit/new_laws.py, new_laws_known.json | 58fcd2685e86d5e2, 55bca91c4e33dc16 |
| audit/new_law_run.py | d74c61062c328d96 at the draw; 475989a0223a152f at the grading (three changes to reading, see the run log) |

**Nothing was open when the draw started.** It started after this commit, 22 December, about 20:41 UTC.

**Question.** Does the final version recover `law + b x1` more often than PySR (length pick), Operon and BMS, on laws nobody has tuned on? The fair_term suite cannot answer this: the factor screen was designed and selected on its 40 laws.

## Drawn: 22 December, 20:39 to 23:42 UTC, once
- 360 laws, seeds 850,000-850,359, all different, all finite in both ranges. Inputs 1 / 2 / 3 / 4: 81 / 93 / 104 / 82 laws; operators 2 / 3 / 4 / 5: 38 / 104 / 101 / 117.
- For the hosts: `data_new_laws/block.npz` (X and y only), sha256 97b344e8d7bdb40f, one sha256 per data set in `block_sha256.json`.
- Kept by the grader, not pushed: truths file sha256 5085b237245c3baf58cf0f8be236fec1cad4469683af6829e317cfa738811fdd, generator's file sha256 9c93d1a25bb22acacbf99d7fe051c7b41bec2bc43af5ab873bbc239dccec9aac. Nobody, the grader included, has read a law; only counts were printed.

## Run log (status fields only)
- 23 December, 00:42 UTC: 18 of 72 shards, 450 rows, all ok. Discarded for drift and run again in full: shard 0 twice on srbench (-33%, -20.4%; moves to host noise), first tries of 4 (-30%), 7 (-27%), 19 (-33%).
- Shard 19: the container restarted during its second run; 9 rows stored, 16 run afterwards at the same factor. It counts if the factor after is within 20% (rule of the plan, confirmed before that factor was known).

- 02:14 UTC: 53 or more of 72 shards, all rows ok. Shards 54 and 64 (srbench), 58 and 68 (trig-operon) handed to faster hosts; only the new host's run counts (synthesis 91bed5b, 02:11; no file of these shards existed then). Full log of repeats, moves and restarts: branch synthesis, notes/new_law_shards.md.
- 02:25 UTC: 58 of 72 shards, 1,450 rows, all ok. 68 runs on grid-mae, 51 on v2-wide, 48 moved to noise after two drifts. Shard 58: trig-operon may have started it about the minute its hand-over rule was committed; no result was known to anyone, bms-a's run counts, trig-operon's is void and kept.
- 02:53 UTC: 70 of 72 shards count, 1,750 rows, all ok; 51 and 61 are running. Shard 51 exists twice. DECIDED at 02:54, both files unopened: noise's run counts (rule committed 02:39:41 on synthesis, 1726006, before trig-pysr-b's run was pushed at 02:51:46); trig-pysr-b's counts only if noise drifts twice. Void runs (51 trig-pysr-b, 58 trig-operon, 54 srbench, perhaps more) are kept and compared after the main grading as a side check.
- CORRECTIONS from the driver session, 23 December 03:47 UTC (its log: synthesis, notes/new_law_shards.md): trig-operon also ran 68 to the end, void; grid-mae's run counts (8db833e). Shard 58 was started by trig-operon at about 02:07:51, before the rule of 02:11, not in the same minute; that first attempt drifted (+26%) and its valid one was pushed at 03:07:35, after bms-a's counting run (02:34), so "the first run within 20% counts" gives bms-a too. Checked: the graded files of 58 and 68 are byte for byte those of grid-bms-a and grid-mae. Void list: 51 trig-pysr-b, 54 and 64 srbench, 58 and 68 trig-operon. The result is unchanged.
- 03:15 UTC: complete. 72 files, 1,800 rows, all ok, none over 125 s (list: synthesis bd58a0da, notes/new_law_files.md; every file's sha256 checked, one code version per method, the same package versions on all hosts).
- **CHANGE OF THE GRADING SCRIPT AFTER THE DATA, before any grade existed** (03:27 UTC): the first start hung while reading one equation (BMS, law 850153, a constant with exponent -1,950,206,221,422,220, which sympy tried to turn into an exact fraction). Decimals with |exponent| > 308 are now read in floating point, for every method; it is the only such row among all equations and fronts, and it reproduces BMS's own training error. Nothing else changed: sha256 d74c61062c328d96 -> 51d96f82e5a8045e.
- **Three equations did not reproduce their package's training error; grading stopped as planned and they were settled before any grade existed** (03:29 UTC). (1, 2) Operon, laws 850249 and 850323: no fault; the package computes in Float32, where large cancelling terms shift the error (371 v 395 at a variance of 322,900; 464 v 486 at 295,876); in Float32 the printed equations match. They are graded as printed, in double precision, like all others. (3) BMS, law 850089: the printed equation gives an error of 678, BMS itself 0.204. With the sign of ONE constant changed it gives BMS's error to 15 digits, and no other sign pattern gives a different function that does. BMS is graded with the corrected equation (in its favour). Cause, found afterwards by the driver session in a repeat of the run: BMS writes the square of a negated term, pow2(-(a)), as "-(a) ** 2", reads that as -(a^2) and fits and predicts with it; our adapter read (-a)^2. Script sha256 now 475989a0223a152f.
- The grader's container restarted at 02:11 UTC; truths file and generator's file match their published sha256.

## Laws
- **Not `rand_classic`**: it changes only the constants of the same 40 classic laws. **Not `sim_rand`**: its families are the grid's random suite and were used in development.
- **New generator, `audit/new_laws.py`:** random unary-binary expression trees (uniform over tree shapes, as in Lample & Charton 2020), 2-5 operators from + - * / exp log sqrt square sin cos, 1-4 inputs, constants log-uniform in 0.3-3. Every method has these operators. It must not be built from our prior, nor as power times library tree: that is exactly what the factor screen proposes.
- **Reject**, by the noiseless function only: not finite on the box or in the extrapolation range; an input without effect; R2 > 0.99 for a linear fit; same as an earlier draw, or as a law of any other suite, after refitting constants.
- **Data as in fair_term:** N = 300, inputs uniform on a positive box, b set so that sd(b x1) = sd(law), noise sd = 5% of the law's rms.

## Size and seeds
- **360 laws, one draw each**, so the law is the unit and there are no repeats.
- Power of an exact sign test at p < 0.05, if 20% of laws are solved by only one of two methods (as on fair_term):

| laws | one side wins 3 of 4 | one side wins 2 of 3 |
|---|---|---|
| 120 | 0.63 | 0.30 |
| 240 | 0.93 | 0.60 |
| **360** | 0.99 | 0.79 |

- **Seeds 850,000-850,359**, with a new salt in the random generator. No stored row uses 800,000-899,999.
- Seeds 860,000-860,049 only to debug the generator (rejection rate, sizes). No method is run on them.
- Sealed holdouts: no seed >= 900,000, no draw taken from them, no look at them. So overlap with them is not checked.

## Order
1. Freeze and commit: our version, package versions and settings, picks, the generator, the grader (`audit_cells.py`), this plan. Someone who does not work on the search writes the generator.
2. Draw the 360 laws; store only data hashes. Nobody reads the laws before all methods are done.
3. Run every method **once**: 120 reference seconds, 8 GB, same host type, speed measured first. PySR and Operon store fronts, all with full-precision constants.
4. Rerun only machine faults, with the same seed, for any method alike. Timeout, out of memory and no answer count as wrong.
5. Grade once. **Right** = the audit's grade (`judge` in `audit/audit_cells.py`: match after refitting all constants, no junk term, constants near the truth) **and the limit guard** (`bounded` in `audit/limit_guard.py`: a match exists with every constant within a factor 10 of its stored value and with its sign, intercept free). A row that fails only the guard is "right form". This was fixed before any law was drawn; on the older suites the guard is only a side count. No change to method, pick or grade afterwards; a later version needs a new block.

## Verdict
- **Main:** right answers against each of the three rivals, exact two-sided sign test over laws, p < 0.05 is ahead or behind, otherwise level. "Best" only if ahead of all three.
- **Second:** squared error in range and in extrapolation (capped at 1, 95% bootstrap over laws); truth anywhere on the front for PySR and Operon, to separate search from selection.
- Reported whatever comes out, with the number of laws that no method solves.

## Cost
360 x 120 s with 4 runs in parallel: 3 hours per method on a reference host, more on slower ones.

## Generator: frozen
- `audit/new_laws.py` sha256 58fcd2685e86d5e2, `audit/new_laws_known.json` 55bca91c4e33dc16. Any later change is a new version and must be stated here, with the reason.
- **Version 2** (version 1: 7deea6a66ad4dd8f), changed before any law was drawn, because version 1 only knew classic, new_forms, nguyen and 54 SRBench problems. Now 416 laws are known (classic 40, new_forms 40, nguyen 12, SRBench 133, wide 18, poisson 8, autofe 7, odd 8, random 102, breadth 48), 234 different forms with at most 4 inputs. A new law is refused if it, **or it plus b x1**, equals one of them up to constants, an outer a + b * and the order of the inputs. Two routes: the form without constants, and a refit of every known law to its values. Controls typed in as trees: 7 known laws are refused, one new law is accepted. The linreg suite is not in the list: its truths have at least 5 inputs, new laws at most 4. The sealed holdouts cannot be checked.
- **Overlap of the 40 tuning laws with the existing suites:** fair_term and classic all 40; wide 10 of 18 laws; new_forms 2 of 40; SRBench 5 of 54 problems; the new laws none, by construction.
- Decided: box 0.5-5, extrapolation 5-7.5, no arm without the linear term.
- Rules added while debugging, all on the noiseless law only: no pole or domain edge inside either range; |f| <= 1e6; nothing that cancels; no own additive x1 term (it would merge with b x1); each input explains at least 1% of the variance; sd(law) at least twice the noise.
- Debug block (50 laws, `audit/new_laws_debug.txt`): all finite in both ranges; 2-5 operators, median 4; depth 2-5, median 3; sd(y without noise) / noise sd from 8 to 39, median 24; for the law alone 4.5 to 20, median 15. The grader accepts all 50 truths, also with constants rounded to 6 digits, and rejects them without b x1 or with its sign flipped (`audit/new_laws_check.py`).
- Limit: 94% of trees are refused because an input is unused, so laws with 4 inputs have more operators than laws with 1.
- With version 1, two environments drew the same law in 49 of 50 cases; one borderline "known law" refit went the other way. So the block is drawn **once**, in the pinned environment (numpy 2.5.5, scipy 1.18.1, sympy 1.14.0), and every method reads that file: `FINAL_MODEL_APPROVED=yes python audit/new_laws.py save FILE`.
- Without that variable the code refuses every seed outside the debug block, and always refuses 900,000 and above. Drawing takes about 75 minutes on 4 cores. (Until 22 December, 20:41 UTC, the real block had not been drawn.) Nobody runs a method on it before the owner has approved the final model.

# Development comparison on 870,000-870,119 (NOT a test)
Entered 23 December, 06:25 UTC, before the draw; ordered by the coordinating session. Old random-law generator, unchanged (58fcd268), open development seeds, `audit/new_laws_blocks.py dev`.
- Compared: a331ec8 and a candidate of search-additive (a frequency scan over composite arguments of sin / cos, plus a fix of the finiteness proof after the deadline), frozen by commit before it sees any row; PySR with both picks beside them.
- **It is the second round of this idea.** The first missed its marks on 28 old laws; the second was allowed after that was known. Only these 120 draws count.
- Hidden truths although the seeds are open: X and y are handed out with hashes; the truths stay with the auditor until all rows are in. The developers do not draw these 120 seeds themselves.
- **Marks 1 and 2 CHANGED at the owner's wish (posterior of the size, not p values), before the draw was finished, before the candidate was frozen and before any row existed.** Before: more right answers with p < .05; lower squared error in range with p < .05.
- **Marks, candidate against a331ec8, all four needed:** (1) improvement in right answers: 80% credible interval above 3 points of 100; (2) improvement in squared error in range (capped at 1): 80% credible interval above max(.01, 10% of a331ec8's gap to the leader); (3) equations of more than 3 times the truth's size: at most a third of a331ec8's number; (4) median time at most +10%. Intervals from `audit/posterior.py`, with its sceptical prior for own variants (sd 5 points and .02); the flat ones are shown beside them.
- The amount in mark 2 is the owner's rule of 23 December, entered before any row existed. Leader = the lowest mean error among a331ec8, PySR and PySR's length pick on these 120 laws (never the candidate). These means are known only after the run, so the amount is computed first, from the graded rows of a331ec8 and PySR, and written down before the candidate's rows are graded.
- **Drawn 23 December, handed out before any fit:** `data_new_laws/dev870.npz` (SEED_X, SEED_y only), sha256 3e6028a2962dd40271f41f438f7d6d3b5b093148fadd3ae6b3b34f1bf1bcf911; hash of every set in dev870_sha256.json. Truths kept by the auditor, sha256 558e6cb75850fe78b1787ae6f84bbe61972a8e94f98bc60519cdd8c211113df8.
- The draw ran in four parallel portions of 30 seeds. The portions did not know each other's laws, so 11 seeds repeated a law of an earlier portion; these, and a twelfth that a redraw collided with, were drawn again with all earlier laws known, in seed order, as one single run does (`audit/laws120_repair.py`). No law occurs twice now. Only the seeds were looked at, no law.
- No claim against PySR follows from this, whatever comes out. Afterwards the 120 laws are ordinary development data. The sealed block 880,000-880,359 is untouched.
- **Candidate frozen 07:32 UTC, before any row:** 2afce9183ba5e70b0d3bce64fa7c6c935bdb1dc7 (search-additive) = a331ec8 + notes/round2.patch; infer.py 4aa82c5c2ae03f62, model.py afae3c7d00f2d774, driver 4ddcb5d468174474. The auditor applied the patch to a331ec8 and got these hashes. It holds four changes (speed commits, best finite state kept, finiteness proof after the deadline, frequency scan), so a gain belongs to the bundle, not to the scan alone.
- Grading script, committed before any row: `audit/laws120_grade.py`; on the rows of the first test it gives the published numbers (right 221 / 246 / 266).
- **Marks 1 and 2 can hardly be passed as they stand** (`audit/mark_power.py`, 07:45 UTC, no row existed). On 120 laws a candidate as good as PySR would pass both in 1% of draws, one as good as PySR's length pick in 11%. The error of a331ec8 is .022 here, so ".01 for certain" is nearly half of it. With rule B (80% interval above 0 AND median improvement at least the amount): 37% and 51%, and 0% without a real change. The owner has been asked. Until they answer rule A, the one above, is in force and B is shown beside it.
- Hosts, 08:12 UTC: shards 0-5 and 12-17 search-additive (12-17 moved there from trig-pysr-b, which had not started any of them), 6-11 trig-operon, 18-23 noise. Only the run of the host named here counts.
- 08:54 UTC, before any equation or error was read: a second PySR run on the 120 laws came in from trig-pysr-b (grid-trig-pysr-b a557aed, results/dev870_pysr.jsonl). DECIDED: the PySR rows inside the 24 shards count, as entered at 08:12; the second run is kept and compared as a side check of how much PySR varies. It sets neither the leader nor the amount.
- Hosts, 08:54 UTC: shards 16 and 17 move from search-additive to noise, no row of them existed. Now 0-5 and 12-15 search-additive, 6-11 trig-operon, 16-23 noise.
- Hosts, 09:17 UTC: shard 11 moves from trig-operon to search-additive, no row of it existed; a run of 11 on trig-operon would be void.
- 23 December: all 24 shards in (360 rows, all ok; hashes in audit/dev870_files.txt). Shards 16 and 17 noise, 11 search-additive. Base version and PySR graded first: ours 69 right, error .0271; PySR 79 / .0178, length pick 86 / .0172. Minimum amount for the error: .01, fixed here before any row of the candidate was graded. No answer from the owner on the rule: rule A counts, rule B is shown beside it.

### Result on 870,000-870,119 (23 December): NOT ADOPTED under rule A, the rule in force
| | base a331ec8 | candidate 2afce91 | PySR | PySR, length pick |
|---|---|---|---|---|
| right of 120 | 69 | 75 | 79 | 86 |
| squared error, in range | .0271 | .0135 | .0178 | .0172 |
| squared error, outside | .187 | .132 | .121 | .123 |
| overlong | 9 | 2 | 0 | 0 |
| median s | 64.0 | 63.8 | 120.6 | 120.6 |

| mark | improvement, sceptical (counts) | 80% interval | amount | rule A | rule B (shown only) |
|---|---|---|---|---|---|
| right answers, points | +3.9 | +1.5 to +6.6 | 3 | no | yes |
| squared error | .011 | .005 to .020 | .01 | no | yes, just |
| overlong at most a third | 9 -> 2 | | | yes | yes |
| median time at most +10% | -0.3% | | | yes | yes |

- An improvement is likely (both 80% intervals above 0), its size is not settled: P(more than the amount) .69 and .57. Rule B would have passed it. B was written down beforehand but not chosen; choosing it now for THIS block would be choosing after the result.
- 95 of 120 equations are identical. The gain in error rests on few laws: 870,016 (.58), 870,008 (.55), 870,062 (.27), 870,108 (.21); without the largest the mean gain is .0089, without two .0043, without three .0021. Right answers: 7 gained (870,002 008 021 059 080 082 108), 1 lost (870,040).
- Candidate against PySR (95%): error level, open (+.003 [-.011, +.027]; length pick +.002 [-.011, +.026]). Right answers: open against the default pick (-3.3 points [-12.0, +5.4]), BEHIND the length pick (-9.0 [-18.1, -0.1]).
- The second PySR run (grid-trig-pysr-b a557aed) gives the same 79 and 86 right, on the same laws, and the same error to four digits: PySR's result does not hang on the host.
- The gain belongs to the bundle of four changes, not to any single one. Nothing here says what it does on mostly linear data.
- Scripts: audit/laws120_grade.py, audit/laws120_side.py; rows: results/dev870_base.jsonl, results/dev870_cand.jsonl. The block is used up: a new decision needs new laws.
