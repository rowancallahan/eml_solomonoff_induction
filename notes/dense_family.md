# The dense linear hypothesis on the synthetic sparse family, 810,000-810,199

`dense_family.py` on the stored fits of a331ec8 (mild-symbolic, results/mild_decide*.jsonl, mild_states.jsonl.gz). gz = log evidence of dense - log sum over the saved graphs. Details per set: results/dense_family.json.

| dense accepted above | wins | of them <= 8 linear terms | graph's terms right there | error |
|---|---|---|---|---|
| never | 0 | 0 | | .177 |
| 0 nats | 52 | 29 | 30 | .159 |
| 3 | 35 | 14 | 22 | .158 |
| 5 | 29 | 11 | 17 | .157 |
| 10 | 17 | 3 | 10 | .166 |
| 20 | 10 | 1 | 6 | .173 |

Sets with a detectable mild term where dense wins: 7, with 10 such terms; the graph found none of the 10.

## How often "no sparse law here" is true, by nats

`dense_curve.py`, `figures/dense_curve.png`: 200 sparse sets (810,000-810,199) and 100 dense ones (840,000-840,099), blocks weighted equally. "Wider reading" also counts as true a sparse-family set with more than 8 terms that use at least a quarter of the inputs.

| lead above | true (80%) | wider reading | dense / sparse sets above |
|---|---|---|---|
| 0 | .75 (.71-.78) | .79 | 76 / 52 |
| 3 | .78 | .84 | |
| 5 | .80 (.76-.84) | .87 | 58 / 29 |
| 10 | .85 (.81-.89) | .93 | 49 / 17 |
| 20 | .89 (.85-.93) | .97 | 40 / 10 |
| 30 | .94 (.89-.97) | 1.00 | 29 / 4 |
| 50 | .95 (.91-.99) | 1.00 | 21 / 2 |

Nats overstate: 5 nats should mean .993, the sentence is true in .80. The numbers hold for these two generators mixed 1:1, not for real data. The lead says "many small linear effects explain y better than the graphs we found", not "no law exists": a search that missed the graph gives the same lead.

## Error left on the dense block

`dense_left.py`, `dense_both.py`; mean over sets, error capped at 1. "Both": the equation as fitted, then the dense state on its residuals (a stand-in for the joint model of dense_remainder.md; it leaves the equation unchanged).

| | equation | dense | more evidence | both | ridge | lasso | best possible |
|---|---|---|---|---|---|---|---|
| all 100 | .597 | .406 | .386 | .350 | .408 | .401 | .239 |
| D, all inputs small (40) | .732 | .378 | .378 | .398 | .379 | .453 | .344 |
| X, large terms + dense (30) | .450 | .348 | .317 | .269 | .350 | .267 | .144 |
| S (30) | .564 | .502 | .465 | .366 | .504 | .466 | .193 |
| sparse family, 200 sets | .177 | .422 | .159 | .149 | | | |

Gain of "both" over the equation on the sparse family: +.028 (95% .019 to .040). "Both" was noticed on the dense block and then run unchanged on the sparse family. A second form, used only if the dense state beats a constant on the residuals, gives .153 and .358: two variants in all. On the 10 pure-noise sets (N) "both" costs .037 -> .055.

"Both" on the 36 real sets with finished folds (`dense_both.py real`): equation .383, dense .469, more evidence .357, both .356, ridge .462. On the 5 wide dense sets: equation .560, both .452, more evidence .373. So a dense answer on the residuals of a fitted equation does not repair wide dense data: there the equation has already taken wrong terms. On sets that are not wide it changes little.

## Second version: the dense state under both noise models (`patches/dense2.patch`)

Where y > 0 the equation is fitted with normal and with lognormal noise, so the dense state now gets both too; nats = best dense state - best log sum over the graphs. `patches/check_dense2.py` passes: equations and scores of a331ec8 unchanged to the bit, evidence right on both scales, Poisson runs (a first draft crashed there). Version 1 is kept.

**Calibration: unchanged at every threshold** (`python dense_curve.py 2`, results/dense_curve2.json). Only 14 of the 300 synthetic sets have y > 0; refitted with both noise models, normal noise wins in all 14, for the equation and for the dense state, and the leads are the stored ones (largest change .1 nats).
**What this does not show:** both blocks have additive normal noise only, so no lead on the log scale was ever tested. On the real sets such leads occur (ames, HousePrices, QSAR-10811, nutrimouse, wheat_quality). For them the shares are carried over by argument, not measured: if ln y follows one of our two generators, the log fit of y is the normal fit of ln y with another price for the exp output (1.4 nats).

### Marks for the log scale, written before any such fit (runs only if the owner adopts the patch)

`patches/dense_exp.py`: the same 300 sets, y replaced by exp((y - mean) / sd), 120 reference seconds, both noise models. Development seeds, already seen on the normal scale. The curve is recomputed as before (both blocks weight 1/2).
1. **Noise model**: lognormal is chosen for the winner (equation or dense state) in at least 95% of the sets.
2. **Same table**: the share of true sentences above 5, 10 and 20 nats differs from the normal-scale table (.80, .85, .89) by at most .05 each. Paired by set, 80% interval reported.
Both hold: one table serves both scales. If not: the log scale gets its own table, from these fits; the patch itself is not changed for it. Fewer than 20 sets above a threshold: that threshold is called open.

## Third version, on the combined search candidate (`patches/dense3.patch`; not merged)

On a331ec8 + search-additive's notes/combined.patch (be9cfad8). Smaller than version 2: the dense state is computed once, in `fit`; the fit of each noise model is not touched. One number, `fit(.., dense=1.)` = prior odds of "many small effects" against the equations; 0 = off (nothing computed). The result gets `dense` (its state, log posterior odds) and `say`, two lines: the equation, always, and which hypothesis won by what odds. Odds beyond 1,000 are written "more than 1,000 : 1": the Laplace step has no more precision. How often such a lead was right is printed for equal prior odds only, because only those were measured. Check: `patches/check_dense3.py`.

**Addition to the marks for the log scale, before any such fit.** The marks above stand. The table they compare with came from the search of a331ec8; the candidate searches better, which can lower the leads by itself. So the same 300 sets are also fitted on the normal scale with the candidate (`LOG=0`), and mark 2 is read against THAT run; against the stored table it is described. If the normal scale itself moves by more than .05 at 5, 10 or 20 nats, the shares printed by `say` are replaced by the candidate's. Order: log scale first, then normal scale.
Second host: `bash patches/dense3_run.sh 0 HOST` (pinned commits, hashes of the patched files checked).

## Result on the log scale (300 + 300 fits, dense3.patch on the combined candidate)

- **Mark 1 MET:** lognormal chosen for the winner in 297 of 300 (mark 95%).
- **Mark 2 MET at 5, 10 and 20 nats:** differences -.02, -.03, -.03 (limit .05).
- **But the shares are lower on the log scale at every lead**, and every 80% interval leaves out 0; at 50 nats, where no mark was set, it is -.06 (-.10 to -.02). The printed numbers are slightly too good for lognormal answers. The lead of the dense state rises by 1.4 nats in the median. Likely cause, not tested: with y > 0 two noise models share the time, so the equation gets half the search.
- **The candidate's search leaves the table as it was:** .80, .85, .89 at 5, 10, 20 nats on the normal scale, the stored values. No replacement by the rule above.
- Error against the true law, on the scale of the law, capped at 1: equation / dense / the winner = .212 / .425 / .179 on the sparse sets and .628 / .406 / .393 on the dense ones (log scale); .177 / .422 / .159 and .597 / .406 / .386 (normal scale).
- The sentence is wrong about the law more often than the odds say: 61 of 200 sparse sets have the dense state ahead. It means "predicts better here", not "there is no sparse law".
- The run: host factor 1.86 at the start on this host. Seven fits were killed for lack of memory (3.8 to 4.7 GB each, four at once on 15 GB), the pool then hung from 20:46 to 21:33 UTC; those seven sets (810054, 810091, 810101, 810149, 840020, 840024, 840085) were fitted afterwards two at a time with the same budget, so they may have had slightly more computing. No factor was measured at the end. Normal scale: runner-7, f681d1dd, 1.48 before, 1.32 after. Graded once, with dense_exp_report.py (committed at 198 of 300 sets).

mark 1: lognormal chosen for the winner in 297 of 300 = 0.990 (>= .95): MET

| lead above, nats | log scale: dense / sparse sets | share true [80%] | normal scale: dense / sparse | share true [80%] | log - normal [80%] | mark 2 | stored table |
|---|---|---|---|---|---|---|---|
| 0 | 75 / 61 | 0.71 [0.68, 0.74] | 76 / 52 | 0.75 [0.71, 0.78] | -0.03 [-0.05, -0.02] |  |  |
| 3 | 62 / 40 | 0.76 [0.72, 0.79] | 63 / 35 | 0.78 [0.75, 0.82] | -0.03 [-0.04, -0.01] |  |  |
| 5 | 57 / 33 | 0.78 [0.74, 0.81] | 58 / 29 | 0.80 [0.76, 0.84] | -0.02 [-0.04, -0.01] | MET | 0.8 |
| 10 | 50 / 22 | 0.82 [0.78, 0.86] | 49 / 17 | 0.85 [0.81, 0.89] | -0.03 [-0.05, -0.01] | MET | 0.85 |
| 20 | 41 / 14 | 0.85 [0.81, 0.90] | 40 / 10 | 0.89 [0.85, 0.93] | -0.03 [-0.06, -0.01] | MET | 0.89 |
| 30 | 30 / 7 | 0.90 [0.84, 0.94] | 29 / 4 | 0.94 [0.89, 0.97] | -0.04 [-0.07, -0.01] |  |  |
| 50 | 22 / 5 | 0.90 [0.84, 0.95] | 21 / 2 | 0.95 [0.91, 0.99] | -0.06 [-0.10, -0.02] |  |  |

lead on the log scale minus normal scale, nats: median +1.38, 10th to 90th percentile -0.0 to +3.9; the winner changes in 10 of 300

## dense4.patch: the wording after the calibration (not merged; dense3.patch stays as checked)

Same computation as dense3.patch, only the text differs: the lower shares of the log scale for both scales, and "are favoured by the evidence over the best equation" instead of "better explained by", with the reminder that a short law may still be true and how often that happened (61 of 200 simulated sets with one on ln y, 52 of 200 on y). The odds are against the sum over all scored equations, so against the best one they are at least that. Check: `patches/check_dense4.py`.

Why not "predict better": Among the sets where the dense state leads, it has the smaller error against the true law in 40 of 61 sparse and 71 of 75 dense sets (log scale), 32 of 52 and 71 of 76 (normal scale); with both blocks weighed 1 : 1 that is 86% and 85%. Above 10 nats: 18 of 22, 48 of 50; 12 of 17, 47 of 49. True as a tendency only, weakest where a short law is true; so the line claims what is computed.

`patches/dense_exp.py` now runs three fits side by side and stops at once when a worker is killed (tested), instead of waiting for ever; the rows are counted at the end.

## TabPFN on the first 100 sets of the sparse family (`results/tabpfn_dev.{npz,jsonl}`, for the auditor's grader)

60 of the 100 sets 810,000-810,099: only those with fewer than 200 inputs (a cut for time, made before the fits; the other 40 are not failures and must be left out for every method compared). Predictions only, no errors computed here. 60 of 60 ok. **36 of 60 took longer than 120 reference seconds (up to 622; field `late`)**: TabPFN is not at equal time there. Factors 1.80 (41 sets), 1.95 (12), 1.97 (7), in three starts, once 1.14 after the last fits: the seconds are rough.

dense4.patch passed `patches/check_dense4.py`, all six points (sha256 4168bab0...): equations, constants and scores equal to the combined candidate's to the bit for prior odds 1, 1,000 and 0. The check covers three simulated data sets and one Poisson run.
