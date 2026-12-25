# main-next: the combined candidate (be9cfad8) with w = 1/2, as plain code
notes/main_next.patch applies to a331ec8. Owner's decision of 23 December, 23:26 UTC. Not merged, not frozen, no sealed test.
- w (Model, fast) is the prior share of plain inputs among the roots, default 1/2. The t, s, c knobs and the switches scan, keep, cheap are gone.
- **Limit for w other than 1/2:** infer.build prices the inputs outside its pool's vs at 1 + log2 p bits, which is their price only at w = 1/2 (at w = .115 it is 2.1 bits too cheap, as in a331ec8). It shapes proposals only; scores and the target are exact for every w. Found by the auditor, left as it is.

## Checks (24 December)
- **Same as the patched code: PASS.** 40 open sets (20 family, 10 nearly linear, 10 laws), no deadline, rule committed before the run (one set had been tried). w = 1/2 against 5e8678d607530715 and w = W0 (.1154, not the rounded .115) against the combined candidate: the same equation in 40 of 40 and 40 of 40, log posterior within 4e-15, the same constants and number of scored states. results/main_next/.
- The first run ran out of memory at 8 GB per fit (4 at a time on 15 GB). 11 sets were done at 8 GB, the other 29 at 3 GB, always the same in all four arms of a set. The check script with that setting is in results/main_next/; the one inside the patch is the version before it, so that the hash of the patch stays.
- **Existing tests pass:** the six of check_v2, check_linear_only, check_split (now with w = W0, the prior it compares with), sanity 80 of 80, check_deadline 5 runs (no wrong prior, answer = refit, 4 of 5 past the deadline by .04 to 1 s), check_finite equal to the stored rows in 13 of 14 parts. Not run: its part "wide" (needs jax); check_merge20 (compares with answers under the old prior).
- By the auditor: four callers of bits without w (one of them found here), fixed; 30 driver fits against the tested code, the same equation in all but one that was cut by the clock.

# main-next 2 (24 December): the line on many small effects is part of the default output
**Approved by the owner on 24 December, as told by the coordinating session (18:30 UTC).** Its later decisions, not the owner's: the sentence "Go by this share, not by the odds: they are too sure." and taking in dense_fast.patch. Not merged, not frozen, no sealed test.

notes/main_next2.patch is ONE patch against a331ec8 = main_next.patch (synthesis 2795a7f, unchanged, still there for the tests that refer to it) + dense7.patch (real-data bbc55ad) + the rest below.

| sha256, first 16 | main-next | main-next 2 |
|---|---|---|
| the patch | ce44464459d9e48d | 54470d42d32ed952 |
| cat infer.py model.py | f71fdb413fa4c58b | dd5bcb2f4e6e0a1d |
| cat infer.py model.py bench_unified.py | - | b8cd2d08fce599f9 |
| model.py + infer.py, lines | 152 + 577 = 729 | 152 + 579 = 731 |

dense7.patch = 1e1c382559b50497, dense_fast.patch = c6d7f0c4ab40f78c. **The hash of infer.py changes** (from 0f44f76d0d566e3d, as with dense7.patch alone, to 91cc316f8815fce8). model.py does not change (7bf5d9371f612b32).

## What is new against main_next + dense7
1. **Where it prints.** `fit` gives `say` in its second result. Normal and lognormal noise: the equation and the line. Poisson: the equation alone, the line is not defined there. linear_only: the equation alone, because all inputs together are already one of its candidates and the line would compare them with a sum that contains them. dense=0: no `say`.
2. **One command**, since no program printed the equation as text: `python bench_unified.py data FILE.csv [noise]`, one header line, y in the last column.
3. **Text:** the sentence above, only where a share is printed.
4. **Speed, two lines in Linear.fit:** an SVD of the inputs instead of the N x N matrix, the same mathematics. Seconds per noise model at p = 10, before -> after: 1,800 rows .84 -> .002; 4,000 rows 12.7 -> not timed; 8,000 rows 108 (2.6 GB) -> .003. The time was spent after the search, outside the time limit, and is not in `secs`.

## Checks
- **Same as main-next: PASS.** 20 open sets (10 family, 5 nearly linear, 5 laws), both results of fit, no deadline, rule committed before the run: noise model, trees, constants, log posterior, evidence and number of scored states equal to the last digit in 40 of 40. check_main_next2.py, results/main_next/check2.jsonl. Many small effects lead on 2 of the 20.
- **SVD against N x N: PASS** (check_dense_fast.py). 240 cases, both noise models, p up to 13 N, equal and constant columns: log evidence within 1.1e-8, fitted values within 2.3e-12 sd. linear_only on 40 sets: the same inputs in all, log posterior within 3.5e-12. So linear_only is no longer equal to main-next in its last digits.
- real-data's check_dense4.py: passes, difference 0.0 (with the NEW text and code).
- check_v2 (check13, kernelcheck, gap_pn, deepcheck, kraft, pathcheck, peelcheck), check_linear_only, check_split: run through. Sanity: 80 of 80. Its first start failed because statsmodels was missing; nothing had been fitted.
- Run afterwards, all pass: **check_deadline** (5 runs: no wrong prior, answer = refit; 4 of 5 past the limit, by .15 to .45 s), **check_finite** (all 14 parts equal to the stored rows, now also "wide", with jax and numpyro installed outside the project), **mixcheck** (largest difference in shares .010 and .004, limit .05; identical to main-next).
- Printed examples of every case: results/main_next/examples2.txt.

## Limits
- The shares and counts (auditor's block, code 186b7737a616e6ad) come from the N x N version. **They stand**: the auditor computed the lead with this code on all 600 rows, largest change 3e-11, nearest lead to a threshold .011 away, so no count changes.
- The line says "more than 1,000 : 1" and then a share of about 93%. The new sentence tells the reader which to use; the odds themselves are not corrected.

## Read by the auditor (24 December, grid-audit 34961ae): confirmed
Rebuilt with the same hashes; the search is main-next's line by line; the SVD agrees with its own log determinant within 1e-12. Two small things, left as they are so that the hash stays; to be taken along if the code changes anyway:
1. A constant input whose value is not exact in binary (1/3) gets a standard deviation of 6e-17 instead of 0, counts as a real input and lowers the evidence of many small effects by about 1 nat; old and new code alike. Cure: compare sd with 1e-12 times the size of the mean.
2. The printed equation shows a dropped intercept as "0 + 2.005*..." and negative terms as "+ -0.25*x2".

# main-next 3 (25 December): clock repair, near-tie note, tidier print
**The owner's words, 25 December: "yes, add the clock fix and the not settled note" (07:01:20 UTC, in the coordinating chat) and "Adopt clock fix" (in the auditor's chat); both relayed to me.** The scope below was set by the coordinating session and the auditor. Not covered: merge, freeze, a new branch, any sealed test.

notes/main_next3.patch is ONE patch against a331ec8 = main_next2.patch (28a78f67) + time_C.patch (search-additive 060382d8, unchanged) + near.py + changes of the output in bench_unified.py. main_next.patch and main_next2.patch stay as they are.

| sha256, first 16 | main-next 2 | main-next 3 |
|---|---|---|
| the patch | 54470d42d32ed952 | cddf69f06966f71e |
| infer.py | 91cc316f8815fce8 | **5e8f56a09b370a60** (the tested repair) |
| model.py | 7bf5d9371f612b32 | 7bf5d9371f612b32 |
| bench_unified.py | bb75526093bd75ed | 693ac486db63446d |
| near.py | - | f6c3188fc3f7f7c3 |
| cat infer.py model.py bench_unified.py near.py | - | 920c437e017543ed |
| model.py + infer.py, lines | 152 + 579 = 731 | 152 + 585 = 737 |
| bench_unified.py / near.py, lines | 114 / - | 117 / 49 |

## The note in the output
- **Rule as confirmed** (notes/near_ties.md, near.py f56e1224a93978b4): odds up to 3 to 1, one line per term, at most 3 alternatives, neutral wording. It stands between the equation and the line on many small effects. Its rates are not printed: they were measured with the old prior share and the combined candidate.
- **Where:** normal noise without the exp output only; all 148 confirmation fits were of that kind. Nothing for lognormal noise, the exp output, Poisson and linear_only. Silence there does not mean settled. The confirmation had 28 to 1,050 rows; more rows are printed too, without a measured rate.
- **Time:** it ends with the time that is left, at least 2% of the budget, like the other last steps. The clock is looked at before every refit, which is not begun if the slowest so far would not fit in. One refit of the reported equation is always made and cannot be cut. Terms not finished are named ("Not checked for lack of time, whether settled: ..."). `near_secs` is in the result.
- **At 1,800 rows most fits use up their limit, so little time is often left for the note.**

## Changes in near.py against the confirmed one, none in the rule
1. The clock (above). 2. The correlations of the inputs used, not a p x p matrix. 3. **An assert is gone that could end a finished fit with an error:** it stopped if a refit of the reported equation was over .5 nats better; at 1,800 rows and a short limit that happened (.52). The better score is the base, as before.

## Print
"0 + " is left out if the intercept was dropped, negative terms are written "- 0.25*x2".
**Left out:** a constant input like 1/3 counts as a real input. The cure sits in infer.py and would change the tested code.

## Checks
- **Same as main_next2 + time_C: PASS**, 20 open sets, no limit, both results of fit: 40 of 40 equal to the last digit (results/main_next/check3.jsonl).
- **The note on real fits: PASS** (check_near.py, results/main_next/check_near.jsonl): 110 open sets with a limit of 40 s (40 family, 10 nearly linear, 20 laws, 40 at 1,800 rows), the note applies to 106. Without a clock its lines are those of the confirmed near.py; scored states, scores, constants and the reported equation are the same before and after it; the printed equation gives the predictions. Longest note with the clock: .92 s, but 3.8 s on 870,925, where one refit takes that long. Cut on 11 of 38 laws at 1,800 rows, on 4 of them for every term. Before the clock was looked at in front of every refit it took up to 12.5 s.
- check_deadline: 5 runs, no wrong prior, answer = refit, 4 past the limit by .06 to 1.0 s. It times fit1, not the note.
- check_finite 14 of 14 parts equal to the stored rows; mixcheck identical to main-next 2; the other parts of check_v2, check_linear_only, check_split run through; sanity 80 of 80.
- real-data's check_dense4.py against main_next: passes, difference 0.0. (A first start against main_next2 + time_C stopped, because the check wants a reference without the line.)
- Printed examples: results/main_next/examples3.txt.
- Not done: the rates of the note at w = 1/2.

## main_next3 read by the auditor (25 December): confirmed
Rebuilt with the same hashes; the assert that is gone could only stop a finished fit; `exact` equals Model.score step for step, by reading and on data. Its own test on 32 other sets without a limit (audit/next3_check.py on grid-audit): answers equal to the last digit, lines equal to the confirmed near.py, the model untouched; with the clock running out at 12 random moments per set no invented line, end within .01 s. Not merged, not frozen.
**Driver of the sealed tests:** family_drive.py e5a20f5939f5bb97 = the version of 76d9e00 (683da5bff1187a06) + audit/family_drive_next3.patch (grid-audit). It runs main_next3.patch and now also checks files the patch adds (near.py). Trial by the auditor: dev_00 20 of 20 the same equations as before, breadth debug set 10 of 10 finished. No sealed set was touched; a freeze and a sealed test need the owner's word.
