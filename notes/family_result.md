# Sealed family test of final-v3: tests 2, 3 and 4 of 4 since 22 December (graded once, 26 December)
Plan, freeze and course of the run: notes/family_plan.md. Full tables: audit/family_test_v3/. 560 sets nobody had opened, 18 arms, 120 reference seconds, one thread. Improvement of ours, 95% interval; for each package its best pick, as "ahead" needs all of them. **Verdicts by the rule fixed on 23 December.** "Ahead" = by more than the minimum (3 points; .01), "ahead (small)" = above 0, amount open.

## Right terms (points of 100)
| rival | main test, 360 (ours 270 right) | other kinds of data, 100 (ours 51) | many small effects, 100 (ours 87) |
|---|---|---|---|
| Operon | 140: +36 [30, 42] ahead | 24: +26 [17, 36] ahead | 59: +27 [18, 38] ahead |
| PySR | 132: +38 [33, 44] ahead | 23: +27 [18, 38] ahead | 35: +51 [41, 61] ahead |
| spike-and-slab | 194: +21 [17, 26] ahead | 44: +7 [-2, 16] **open** | 78: +9 [4, 15] ahead |
| susieR | 182: +24 [20, 29] ahead | 38: +13 [3, 23] ahead (small) | 78: +9 [3, 16] ahead (small) |
| lasso | 93: +49 [44, 54] ahead | 15: +35 [24, 47] ahead | 56: +30 [21, 40] ahead |

## Squared error in range (positive = ours lower)
| rival | main test (ours .144) | other kinds of data (ours .202) | many small effects (ours .539) |
|---|---|---|---|
| Operon | .176: +.032 [.020, .047] ahead | .275: +.072 [.009, .140] ahead (small) | .604: +.064 [.037, .099] ahead |
| PySR | .222: +.078 [.058, .102] ahead | .332: +.130 [.063, .200] ahead | .631: +.090 [.060, .133] ahead |
| spike-and-slab | .164: +.020 [.004, .038] ahead (small) | .215: +.014 [-.044, .066] **open** | .520: -.019 [-.044, .005] **open** |
| susieR | .204: +.060 [.042, .079] ahead | .255: +.054 [-.008, .112] **open** | .484: -.056 [-.087, -.021] **BEHIND** |
| lasso | .196: +.052 [.037, .069] ahead | .190: -.010 [-.073, .044] **open** | .379: -.160 [-.208, -.115] **BEHIND** |
| ridge | not run | not run | .386: -.153 [-.212, -.096] **BEHIND** |

## What may be said, and what not
1. **Best at naming the terms in the main test:** ahead by more than the minimum of every rival that ran there, BMS and SISSO++ on their sets included.
2. **Error in the main test:** ahead of every rival, but of spike-and-slab with the term library only by a small amount. So not "best at predicting by the minimum amount".
3. **Against PySR and Operon the lead holds in all three blocks and at both goals** (Operon's error on other kinds of data: small).
4. **Inside our recipe only:** the lead over spike-and-slab at both goals, and the lead in error over lasso and susieR. On other kinds of data they are not shown to be worse. All three linear packages do best there on x alone.
5. **Many small effects: BEHIND ridge, lasso and susieR in error.** Expected. In 28 of the 40 sets without any large term our equation is a short law for a dense truth (Operon 27, PySR 17-27). The "many small effects" line spoke against the equation in all 28 (rerun, last section).
6. **Purely linear sets:** the main test's 180: spike-and-slab names the terms as well as we do (157 v 159), and lasso's own fit has .031 [.015, .050] less error. Other kinds, 50 sets: lasso .104 [.041, .189] less. Not shown to be close to lasso and spike-and-slab's own fits. More than 8 linear terms: lasso .195, ours .272.
7. **Hidden mild terms** (102 sets of the main test): ours finds 111 of 169 with .17 false symbolic terms per set; Operon 71 with .95, PySR 72 with 1.20; spike-and-slab with the library 96 with 1.99. On other kinds 20 of 47, and one linear set in seven gets a false symbolic term (main test: none of 180).

## Side group, added after the draw: sets with p <= 50
| | main test, 129 sets | other kinds, 26 | many small effects, 23 |
|---|---|---|---|
| right: ours / BMS / SISSO++ (better pick) | 101 / 37 / 50 | 12 / 8 / 10 | 21 / 10 / 11 |
| verdict BMS; SISSO++ | ahead +49 [40, 58]; ahead +39 [30, 48] | open; open | ahead; ahead |
| error: ours / BMS / SISSO++ | .064 / .200 / .103 | .042 / .254 / .126 | .324 / .573 / .410 |
| verdict BMS; SISSO++ | ahead; ahead +.038 [.021, .063] | ahead; ahead | ahead; open |

## Checks
- Rows equal to the hosts' branches; all moves allowed; frozen graders by hash. Two repairs before any grade was seen: one BMS equation read as BMS computes it; reference lines handed over as predictions (`audit/floor_pred.py`), because two frozen scripts did not fit together.
- **Error, own code** (`audit/family_recount.py`): the same means for all arms and blocks, except PySR 120 on other kinds, .538 v .529: one equation (830052) divides by 0 at 13 points until it is simplified; the grader reads it in PySR's favour. It is not PySR's best pick.
- **Right terms, own code** (`audit/linear_right.py`): the same count for all 15 equation arms on the 180 linear sets. The mild sets have no second count of their own.
- **Our one crash (830079) is a defect of the frozen version:** the near-tie note stops with an assertion when a refit of the finished equation has no finite score, and the equation is lost. The auditor had approved near.py without finding this. It counts as a failure here. The repair (print the equation, leave out the note) is a change after the freeze.

## Limits
- We wrote the recipe of the main test, and laws of unnested terms are the form of our model. The "other kinds" block was written by the auditor before the freeze to test just this, and there the lead over the linear packages is not shown.
- At most 500 rows and 1,000 inputs. Large laws with many rows, a known weak spot, are not covered. Nothing here is real data.
- PySR and Operon run with one thread and 120 s, at the sizes chosen on development data. VaSST and TabPFN were not in the test.
- 100 sets show only medium and large differences: "open" is not "equal".
- These 560 sets are development data from now on.

## Absolute error (planned secondary measure; no verdict, added after the main tables were read)
Mean distance from the truth, relative to the truth's mean distance from its median, capped at 1. One code only (`MAE=1 audit/family_recount.py`), the one that agreed on the squared error.

| best pick | main test | other kinds of data | many small effects |
|---|---|---|---|
| ours | .239 | .285 | .663 |
| spike-and-slab | .289: +.050 [.034, .067] | .354: +.068 [.016, .121] | .662: -.001 [-.020, .023] |
| Operon | .294: +.054 [.041, .070] | .341: +.056 [.001, .114] | .728: +.066 [.042, .095] |
| PySR | .340: +.101 [.081, .123] | .427: +.142 [.084, .203] | .755: +.092 [.062, .130] |
| lasso | .345: +.105 [.090, .122] | .355: +.070 [.015, .123] | .533: -.130 [-.165, -.094] |
| susieR | .347: +.107 [.089, .127] | .407: +.122 [.063, .182] | .651: -.012 [-.038, .018] |

On other kinds of data ours is lower than every package here, while the squared error is level with the linear packages: ours is closer on many sets and far off on some, which the square punishes. **The main goal is the squared error; its "open" verdicts stay.**

**Failures and late fits:** ours 1 crash (830079). PySR 120: 4 late (main test 3, other kinds 1). All others none. Side group none.
**Departures:** 18 hosts stopped by the owner's order (109 open jobs moved), 1 job moved after two drifts, 3 files of the side group moved after two drifts.

## Added after the grading, 26 December (asked for by the coordinating session; changes no verdict)
- **Would absolute error change a verdict on error** (same rule, amount .01, all picks)? Yes, in these cells. Main test: spike-and-slab from "ahead (small)" to ahead. Other kinds of data: spike-and-slab, lasso and susieR from open to ahead. Many small effects: susieR from BEHIND to open. Unchanged: PySR ahead everywhere; Operon ahead, on other kinds of data by a small amount; lasso and ridge ahead of us with many small effects (ridge .542, ours .663: -.121 [-.163, -.078]). The squared error was fixed as the main goal before the test, so none of this counts as a verdict.
- **Second count of right terms on the 180 mild sets of the main test** (`audit/mild_right.py`: equation as a black box, no splitting into terms): ours 113 (grader 111), Operon 51 (51), PySR length pick 57 (55), spike-and-slab on x 37 (37), all other arms within 2. At most 5 sets differ per arm, all at the edge of the rule: sin(x) for sin(1.04 x), which the grader rejects because no constant is printed; two sines of neighbouring frequency for one, which it accepts; one intercept-only answer lost to rounding in the new count. No verdict depends on them.
- **Repair of the crash reviewed** (branch final-v3-fix, 46c25c6; owner's word 05:37-05:38 UTC in the coordinator's chat: fix it if it can be fully fixed, stopping is acceptable). It cannot change an equation, a score or a search step: the limit in Model.fit keeps its default, the note runs after the equation is final, and the new branch is taken only where final-v3 always stopped. **But it is not complete:** on data built to provoke the crash (`audit/near_crash.py`) final-v3 stops in 763 of 1,443 fits, the repair in 37, 13 of them below the limit. There the refit that starts at the finished solution ends somewhere else, without a finite score. Suggested: do not refit the reported equation at all, but take its stored constants and score and compute only the Jacobian there; it was finite when the equation was scored.
- **New repair, 9db21775: PASSED** (final-v3-fix; near.py 447dae67140419d9, bench_unified.py 934f2d3eac0b1b8b; infer.py and model.py are those of final-v3). The note uses the stored constants and score, no refit of the reported equation. No stop in the 1,443 provoked fits. Same finished fit judged by both versions without a time limit (`audit/near_same.py`), 93 open sets: 92 notes identical to the letter, 27 of them not empty. The one that differs (830005) has badly determined constants (two oscillating terms in x11): the old refit moved away from the reported equation. Equations, scores and search are untouched. The guess of the refit time (10 slopes) only decides when the note stops for lack of time. The sealed result stays that of final-v3, crash included.
- **Second count of right terms, the other two blocks:** other kinds of data, 50 sets with mild terms: 12 arms equal, the others 1 set apart (ours 16 v 15). Many small effects, 30 sets, the 8 most relevant arms: none more than 1 set apart, always the same set (845022), by rounding. So both counts of right terms now exist for all sets with mild terms; no verdict depends on a difference.

## The line on many small effects and the near-tie note (rerun of final-v3 on the opened sets, 26 December; no grade changes)
The sealed rows did not store them. `audit/line_rerun.py`, `audit/line_report.py`; 456 of 460 equations are the same as in the sealed run (4 cut by the clock elsewhere).

| part | sets | line leads | by > 10 nats |
|---|---|---|---|
| many small effects, no large term (D) | 40 | **40** | 31 |
| the same with large linear terms (X) / also mild terms (S) | 30 / 30 | 18 / 15 | 14 / 7 |
| main test, linear (L) / mild (M) / mild only (N) | 180 / 162 / 18 | 38 / 26 / 2 | 12 / 2 / 0 |

- **Point 5 of the result is answered: in all 28 sets where our equation was a short law for a dense truth, the line spoke against it.** The equation alone misleads there, the whole output does not.
- **False alarms: 66 of 360 in the main test (18%),** 29 of the 81 sets with more than 8 linear terms, 37 of the other 279. In 45 of the 66 the equation was right. By more than 10 nats: 14 of 360, by more than 30: none.
- **The printed shares hold.** Printed .79 / .84 / .90 / .92 / .93 / .93 above 0 / 5 / 10 / 20 / 30 / 50 nats; here, weighed 1 : 1 in the same way, .80 / .88 / .93 / .98 / 1 / 1 (73, 57, 52, 40, 28, 19 dense sets against 66, 29, 14, 3, 0, 0). The printed numbers are cautious, they need no change.
- **The near-tie note speaks much less here than on sine laws:** on 26 of the 89 wrong equations (29%) and 15 of the 271 right ones (6%). Before, on development laws with sines: 62% and 7%. So silence of the note is no sign that the equation is right.
