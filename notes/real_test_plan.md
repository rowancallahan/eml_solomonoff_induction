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
