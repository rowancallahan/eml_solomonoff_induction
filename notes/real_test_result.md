# Real data, TEST half: result (test no. 5, 26 December, one use, graded once)
**On measured real data our method is not ahead of any package. It is BEHIND lasso and spike-and-slab on the plain inputs, and far behind TabPFN; against Operon and PySR everything is open.** Version final-v3-fix 9db21775. Rules fixed before: `notes/real_test_plan.md`.

19 measured sets, 5 folds, 120 reference s, one thread. Error = held-out squared error / that of the training mean, capped at 1. Difference = rival - ours, posterior with 95% interval.

| rival (pick) | rival | ours | difference | verdict |
|---|---|---|---|---|
| spike-and-slab, x, own coefficients | .482 | .554 | -.062 [-.179, -.018] | **BEHIND** |
| lasso, x, own coefficients | .482 | .554 | -.061 [-.180, -.021] | **BEHIND** |
| susieR, x, own coefficients | .507 | .554 | -.042 [-.114, -.003] | BEHIND (just) |
| ridge | .521 | .554 | -.024 [-.149, +.036] | open |
| PySR 30, picked | .540 | .554 | -.007 [-.102, +.040] | open |
| Operon, MDL at the estimated noise | .545 | .554 | -.009 [-.144, +.126] | open |
| Operon, default | .555 | .554 | +.002 [-.140, +.139] | open |
| PySR 120 / picked | .548 / .560 | .554 | .000 [-.103, +.059] / +.012 [-.082, +.063] | open |
| PySR 30, default | .572 | .554 | +.024 [-.082, +.084] | open |
| BMS (10 sets, p <= 50) | .507 | - | +.013 [-.053, +.068] | open |
| SISSO++ (10 sets), both picks | .542 / .544 | - | +.048 [-.022, +.107] / +.053 [-.024, +.095] | open |
| TabPFN (reference, no equation, no time limit) | .398 | .554 | -.148 [-.274, -.081] | behind |

- "Open" is not "equal": the intervals against Operon and PySR are +-.1 wide.
- **Do not quote as leads:** ours is formally ahead of lasso and of one pick of spike-and-slab on the term LIBRARY. Lasso lost up to 31 of 105 folds to the time limit there; on the sets without lost folds its own prediction is better than ours (.454 v .501, -.044 [-.098, -.010]). Both packages beat us on the plain inputs, so by the rule (all picks) we are ahead of neither.
- The best pick of a package was not chosen in advance; all are shown.

## Where it goes wrong (looked at afterwards, exploratory)
- **NIR** (166 rows, 235 strongly correlated inputs, one per wavelength): ours 1.22, worse than the mean; Operon .12, lasso .16, ridge .16, TabPFN .04. In one fold our equation was exp(sum of six inputs with coefficients in the thousands), 4.2 times the error of the mean. Without NIR, chosen after seeing it: lasso -.029 [-.050, -.007] and spike-and-slab -.030 [-.060, -.004] still ahead of us, susieR open, PySR and Operon open.
- **Santander** (4,443 inputs): ours 1.15, also worse than the mean; PySR .90-.98, TabPFN .76.
- The gap to the linear packages lies in the 9 sets with more than 50 inputs (lasso -.116 [-.343, -.042]); on the 10 smaller ones it is open (-.014 [-.037, +.016]).
- Fits: one equation with few terms. The rivals' winning predictions average or shrink over many inputs.
- **The "many small effects" line** leads in 65 of 105 folds. Predicting with it where it leads gives .548 instead of .554: -.008 [-.022, +.020], no real help.
- Near-tie note: in 30 of 105 folds.
- Absolute error (secondary): TabPFN .533, lasso .638, ours .650, spike-and-slab .650, ridge .652, PySR .661-.692, Operon .664/.665. The picture against lasso and spike-and-slab is milder there.
- Operon's equations explode on single folds of machine_cpu, kdd_coil_2 and places (up to 5e6 times the error of the mean); the cap at 1 per set limits that. Computed in Operon's own 32-bit numbers it is the same.

## Not counted as measured (marks opened after grading, `audit/real_test_v3fix/marks.txt`)
auction_verification is a simulation; the origin of degelder is not documented. Table in report.md, no claim.

## Checks
- 95 of 95 jobs, 2,105 rows; every file equal to its host's branch, one driver hash per job type, data hashes equal to the export, speed drift below 20%, no fit read the held-out y (`audit/real_out_check.py`). Moves: 1 after two drifts, 4 to idle hosts, not started before. Our 105 fits: no crash, none late.
- **Second count with separate code** (`audit/real_recount.py`): the 18 equation arms and own predictions it covers agree to 1e-10, except PySR 120 on autoHorse (.006 on that set: a cosine of a huge number, rounding decides). Not covered: ridge, the own predictions on the library, the second pick of SISSO++, our line.
- susieR on the library crashed in 3 folds of degelder: OUR term library made columns up to 1e155 there (cubes of extreme values), and susieR stops on them. A fault of the wrapper, not of susieR; it touches no measured set.
- Operon's default equation on one fold of machine_cpu does not repeat its training error exactly (.0249 v .0242 of the variance, 32-bit rounding).
- The sets are public: any package, and TabPFN's makers, may have seen them. TabPFN needs no equation and had no time limit.

## What it means
- The lead in the family test (sparse made-up laws) does not carry over to prediction on real tables. Nothing is said here about right terms: nobody knows the truth of a real set.
- **These 21 sets are development data from now on. There is no second TEST:** a later version cannot be confirmed on them.
