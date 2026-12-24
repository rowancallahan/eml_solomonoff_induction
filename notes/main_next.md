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
- The shares and counts (auditor's block, code 186b7737a616e6ad) come from the N x N version. The search is the same and the lead moves by 1e-8 at most in the cases checked, so I expect no change; the block was not run again.
- The line says "more than 1,000 : 1" and then a share of about 93%. The new sentence tells the reader which to use; the odds themselves are not corrected.
