# New real data sets: split and grading
Fixed by the auditor on 23 December, before any method ran on one of the 40 sets. Selection rule: branch real-data, notes/real_sets_rule.md. The coordinating session had removed 15 of the 55 picked sets before.

## Split
`audit/real_split.py` -> `data/real_split.json` (both name lists, the download hash of every set). Drawn at random within the three groups; seed 381894213 = first 8 hex digits of the sha256 of the list at real-data 9a2fc4f, a file the auditor did not write. One draw, not repeated.
sha256 of the sorted names: development 24453d78983c6e0e, TEST 96a0725d6c4731ee.

| development, 19 | n | sets |
|---|---|---|
| wide | 8 | Acute_Myeloid_Leukemia, QSAR-TID-10811, QSAR-TID-8, cellulose, nutrimouse, pollution, riboflavin, tecator |
| mid | 6 | HousePrices, Mercedes_Benz_Greener_Manufacturing, ames_housing, mu284, plasma_retinol, sensory |
| small | 5 | analcatdata_olympic2000, fiat-500, newton_hema, visualizing_soil, wheat_quality |

| **TEST, 21** | n | sets |
|---|---|---|
| wide | 9 | NIR, Santander_transaction_value, autoHorse, cocomo_numeric, datafls, degelder, nir, pdgfr, triazines |
| mid | 7 | cps_85_wages, ct_slices, infrared_thermography, kdd_coil_2, kings_county, mtp, yeast |
| small | 5 | Moneyball, Salaries, auction_verification, machine_cpu, places |

Decided before the draw:
- The two QSAR-TID sets stay together (the same 1,024 columns, another target).
- riboflavin goes to development: it was already used in this project (comparison with TabPFN).
- NIR (chemometrics, fermentation mashes) and nir (kohonen, mixtures of three liquids) are from different studies and were drawn separately; so were the house-price sets of different cities.
- Six more sets lie in the project's data collection but appear in no result row on any readable branch: tecator, pollution, machine_cpu, kings_county, Moneyball, auction_verification. They were drawn like the others; the last four are in TEST.

What this does not protect against: the sets are public and well known. Packages, defaults and people have seen many of them.

Seen of the 21 TEST sets before the split, according to the real-data session: N, p, column names and the number of distinct y values; no y values, plots, summaries or fits. Its copies are deleted and `real_sets.py` refuses them without FROZEN (real-data 04ba9d8). Cleaned X and y of the 19 development sets are hashed there (data/real_sets/clean_hashes.json).

Beside the folds that session runs extrapolation splits on the development half (train below, test above about the 70% point of one input). They are exploratory: not part of the graded test unless entered here before it. On the two QSAR sets the inputs are 0/1, so that split is a shift to an unseen group, not extrapolation.

## Grading
- 5-fold cross-validation, one repetition, folds from `audit/real_folds.py`, the same for every method. Everything a method learns from data (scaling, choice of inputs, settings) uses the training folds only. 120 reference seconds and 8 GB per fit, one thread.
- **Error of a data set = squared error over all held-out rows / squared error of the training means.** 1 = no better than the mean. Main number: the mean over data sets, each capped at 1, as in the other suites. Beside it: the median without a cap, the number of sets worse than the mean, and the size of the equation.
- A failed, late (over 125 s) or not finite fit counts as the training mean for its fold.
- **Comparison** (changed on 23 December by the owner's decision, before any run on TEST; it was a sign-flip test): posterior of the paired improvement over data sets, verdict by the 95% credible interval against a minimum amount of .01, `audit/posterior.py`, as in notes/family_plan.md. PySR, Operon and the linear packages count with both picks, as in notes/family_plan.md: "ahead" must hold against both.
- **Three groups, never mixed in one ranking:** equation packages (ours, PySR, Operon; BMS and SISSO++ only for p <= 50, as a side group); linear packages (lasso, susieR, spike-and-slab, on x and on the term library); TabPFN as a reference for prediction without an equation. "Best equation" is a statement about the first group only; the errors of the other two stand beside it.
- Results by group (wide, middle, small) are shown but not tested: 5 to 9 sets each.
- Power: with 21 sets only a fairly regular lead can put the whole interval above the amount. "Open" will be the likely answer and must not be read as "equal".
- Settings of all methods are chosen on the development half only and hashed before TEST.

## Rule for the TEST half
Used once per frozen version, entered in the running count of notes/family_plan.md before it is run, reported whatever comes out. **There is no second TEST:** after one use the 21 sets are development data, and a later version needs newly collected sets. So it should be used last, after the family test.

## Measured and simulated sets (23 December, before any result on TEST)
Ten of the 28 older development sets turned out to be simulated. So for the TEST half, fixed now:
- **Every claim about real data uses the sets that are documented as measured.** Sets that are simulated, or whose origin the documentation leaves open, are shown in a separate table and enter no claim.
- The auditor has marked the 21 sets from names and documentation only. The list is encrypted in `audit/real_marks.txt.enc` (key: the one of the breadth block, held by the owner and the auditor) and opened after the test. Enough measured sets are left for the planned test.

## New development sets against the TEST half (23 December)
70 candidates (real-data ee15ca4) against the 21 sets, `audit/real_overlap.py`: value sets of all numeric columns, both ways, with a shifted copy as the measure of chance. **No candidate holds the rows of a TEST set; none has to go.** At most two columns of one pair agree by more than 30%, all of them counts or small whole numbers. Not compared by content: six files above 40 MB (taxi trips, insurance claims, music, trees, houses in California, colleges) and one without a usable column (solar flares); by description none is a TEST set. The TEST files were read for this comparison only; no value, summary or fit was printed.

# TEST half: entered on 26 December, 06:20 UTC, before any export or fit (test no. 5)
**Owner's word** (coordinator's chat, 26 December, 06:05:55 UTC, read there by the auditor): "Okay, sounds good. Run it when it's ready.", in answer to: "If the auditor passes the fix, should I run the 21 held-back real datasets once with `final-v3-fix`, TabPFN included?" The fix has passed (notes/family_result.md). **Once, all 21 sets. NO FIT BEFORE THE AUDITOR'S WRITTEN GO:** the hashes of the drivers and the assignment are still missing below.

**Ours:** final-v3-fix 9db21775 (infer.py 5e8f56a09b370a60, model.py 7bf5d9371f612b32, bench_unified.py 934f2d3eac0b1b8b, near.py 447dae67140419d9), defaults, normal noise asked for as in every earlier real run. Verdicts rest on the printed equation alone.

| group | arms | settings |
|---|---|---|
| equations | ours; Operon (both picks); PySR 30 and PySR 120 (both picks each) | exactly those of the family test |
| equations, side group, sets with p <= 50 after cleaning | BMS; SISSO++ (both picks) | those of family_side.py 8e5e5b5c8d36ce95 |
| linear packages | lasso, susieR, spike-and-slab on x and on the library, the 14 arms of the family test | the same, but the library WITH 1/x: written in family_lib.py on 23 December ("keep inv=True for real data") |
| ridge | 5-fold penalty inside the training rows, `family_floor.ridge_cv`'s rule | computed by the auditor, no choice in it |
| reference, outside every ranking | TabPFN 10.5.0, weights v2, defaults, CPU, one thread | no 120 s limit: a late fit counts and is marked; stopped after 30 minutes, then it is a failure; above 500 inputs marked |

- **Data:** cleaned by real_sets.py as fixed on 23 December, at most 1,500 rows; folds of `audit/real_folds.py`. The auditor exports. The export holds, for each fold, X and y of the training rows and X of the held-out rows (read by TabPFN only). **No fit sees the y it has to predict. But every row is a training row in the other four folds, so all y are in the files:** the protection is that a driver opens one fold only and that nobody looks, not that the values are missing (pointed out by synthesis; the auditor had claimed more). Columns constant in the training rows are removed, the same for all. 21 x 5 = 105 training sets.
- **Limits:** 120 reference seconds (TabPFN excepted), 8 GB, one thread, four fits side by side, host factor before and after, over 20% apart: the shard runs again; moving rule of notes/family_run.md. Late over 125 s, failed or not finite on a held-out row: the training mean (squared error) or training median (absolute error) counts for that fold, for every method alike. No error is trimmed, no prediction clipped.

## What is read, fixed now
1. **Main number: squared error**, all held-out rows / that of the training means, capped at 1 per set, mean over the MEASURED sets. Paired posterior over sets, 95% interval, minimum .01, as everywhere. Main comparison: ours against PySR and Operon; "ahead" needs all their picks.
2. **Beside it, same rule:** ours against each linear package, ridge included; against TabPFN as a distance, no ranking.
3. **Secondary, no verdict:** absolute error (/ the training median's, capped at 1); median error without a cap; sets worse than the training mean, by name; failed folds; size of the equation; wide / middle / small; ours, share of folds in which the "many small effects" line leads and the error with it (the driver stores lead, line and near-tie note this time).
4. **Measured or not:** the auditor's marks stay encrypted until every row is graded, then are opened and published. Sets not marked as measured stand in a table of their own and enter no claim.
5. The rows are opened once, when all are there.

## What 21 sets can say
- "Ahead" or "BEHIND" only for a regular difference. The 103 development sets, five times as many, gave intervals of about +-.03 against Operon; here expect about +-.07. **"Open" is the likely answer and is not "equal".**
- Nothing about right terms: nobody knows the truth of a real set.
- The claim is about this version, these packages at 120 s and one thread, and public tables of at most 1,500 rows. The sets are public: packages, defaults and people may have seen them.
- Whatever comes out is reported in the first sentence, a lead of a rival included. There is no second TEST: afterwards these 21 sets are development data.

**Still to be entered before the go:** hashes of the exported files; real_block.py, the drivers, the assignment and the TabPFN set-up; the auditor's trial of all of them on development sets only (at least one wide set of over 1,000 inputs, one with y of few distinct values, one R set).

## Review of the programs, 26 December (synthesis dd467a5; no sealed set exported yet)
- **Read and accepted:** real_block.py aac435d94511cfc5, real_drive.py c1fa21203293c50e, real_lin.py fa163932280769c6, real_tab.py dab5b7ac91659679, real_side.py 4c8ea809b64fdc6c, real_host.sh fa53ab1698c4b54f, real_collect.py 25ba2c5557d3733c. The frozen family drivers are imported unchanged and checked by hash; a fit can open only the arrays of its own fold, stores which it read, and the collector asks for exactly these.
- **Grader:** `audit/real_grade.py` acd151eb39da1f1f. Held-out y from the auditor's own cleaned sets, the export is compared array by array. Tried on the development trial (fold 0 of 5 sets): export identical, 34 of 34 usable equations give the same held-out error in separate code (relative difference 3e-11), late and not finite fits count as the training mean. Added as a secondary line, no verdict: "ours+line", the prediction of "many small effects" where that line leads.
- **Known from development sets before the freeze:** lasso on the term library runs into the 120 s at 1,000 to 1,200 inputs; that is its failure by the rule. TabPFN took 371 reference seconds at 1,023 inputs.
- R sets: the pinned builds of r_packages.json were fetched again, hashes right; two development sets exported with R 4.5.2 give the recorded CSV hashes.
- Open: second trial with these drivers, Acute_Myeloid_Leukemia as stand-in for the largest set, assignment. Then export, then the go.

## Second trial passed; limit changed and data exported BEFORE any fit (26 December, 08:25 UTC)
- **Trial 2 and the wide stand-in** (1,200 x 4,251, synthesis dd467a5, programs unchanged): ours, Operon, PySR, susieR and spike-and-slab on x finished. Out of time: lasso on x, and lasso, susieR and spike-and-slab on the library; none by memory.
- **CHANGE, late = over 135 s instead of 125, for every method** (proposed by synthesis, decided before any sealed fit). Every search stops at 120 s, but on wide sets PySR needs 5 to 9 s more to finish (128 and 129 s at 4,251 inputs, 126 at 1,023). Counting that as a failure would hand us its wide sets. Ours ended at 105 s there and gains nothing. The linear packages have no answer before they are done and are stopped at 120 s by their own program, as in every earlier run.
- **Added, no verdict:** each rival also on the sets where neither it nor ours lost a fold, because a package that runs out of time on the one very wide set (03) counts as the training mean there.
- **Grader now** `audit/real_grade.py` 46f14212bb141776 (these two changes only).
- **Export:** `data_real_test/`, 21 files, hash list d0b090455e9da4ff, made by real_block.py aac435d94511cfc5 from the cleaned sets with their recorded hashes, compared array by array; arrays X, y (training), Z (held-out inputs), c (column numbers) only. 11 sets with p <= 50: 00 02 04 06 07 09 11 12 13 14 18. The auditor has seen names and sizes, no value.
- In the family test 4 fits of PySR 120 took 126 to 140 s and counted as failures (3 would pass at 135). It is not PySR's best pick there; no verdict depends on them, that result stays as it is.

## Lasso's timeout on wide sets, before any fit (question of the coordinating session, 26 December)
Not a fault of the wrapper: scikit-learn's LassoCV follows 100 penalties down to 1/1000 of the largest, and about nine tenths of the time go into the far end. Measured on development sets: QSAR-TID-8 65-75 s against 6 s with a path down to 1/100, held-out error the same to .001; riboflavin the same or lower; cellulose 82 against 12 s, but there the best penalty is the last of the short path (.264 against .270). glmnet stops at 1/100 when there are more columns than rows.
**Rule for every LassoCV call of this run:** more columns than training rows: the short path first; if its last penalty is chosen, the full path as before. Otherwise unchanged. It can only help lasso. The driver changes for this alone; its new hash follows with the job list.
In the family test no lasso fit ran out of time; nothing changes there.

**Export replaced, 26 December, 08:55 UTC, before any fit.** The auditor's machine had pandas 3.1.2; the cleaned sets were defined with 3.0.5, and two development sets missed their recorded hash because some decimals are read differently in the last digit. For the sealed sets no recorded hash exists, so this would have gone unnoticed. Repeated with the pinned versions (pandas 3.0.5, numpy 2.5.3), under which the development sets that were tried match: 17 of 21 files hold the same numbers, sets 00, 05, 10 and 20 differ by at most 1e-12 relative. New hash list **c91a0bf3b04c30a9** replaces d0b090455e9da4ff (commit b37786a). Grading uses the same environment.

**Lasso, final rule** (replaces the one above; synthesis and the auditor had each found half of it). Default = as frozen. Only where columns > training rows AND rows x columns > 1,000,000: selection = "random" (random_state 0) and the path down to 1/100 first; if its last penalty is chosen, the path down to 1/1000. Measured on 1,200 x 4,251: default over 120 reference s, short path alone 227-254 s raw, random order alone 129 s raw, both 25-31 s raw, held-out error the same (.3227 / .3223 / .3226). On small sets the random order can be a little worse (riboflavin, one fold .314 against .276), therefore the limit on size. The limit is a round number, chosen for cost, not from errors.

## GO, 26 December, 09:52 UTC, before any fit
Checked: synthesis c70c689b changes real_lin.py alone (fc939efbfc50864a; the other six programs as accepted); its lasso rule is the one above, all three branches tried here (default identical to scikit-learn's; short path; short path, then full). List synthesis 7cb734b7, notes/real_shards.tsv 7e17f1dcef38e4db: the 95 jobs of the plan, each once, real-1 .. real-5. Data b37786a: 21 files match their hash list. No branch real-1 .. real-6 existed.
Seen on development data and expected again: lasso with the library runs out of time on wide sets, susieR with the library at about 4,000 inputs. These are failures by the rule; the comparison on the sets where neither side lost a fold stands beside it.
