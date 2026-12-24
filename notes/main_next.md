# main-next: the combined candidate (be9cfad8) with w = 1/2, as plain code
notes/main_next.patch applies to a331ec8. Owner's decision of 23 December, 23:26 UTC. Not merged, not frozen, no sealed test.
- w (Model, fast) is the prior share of plain inputs among the roots, default 1/2. The t, s, c knobs and the switches scan, keep, cheap are gone.
- **Limit for w other than 1/2:** infer.build prices the inputs outside its pool's vs at 1 + log2 p bits, which is their price only at w = 1/2 (at w = .115 it is 2.1 bits too cheap, as in a331ec8). It shapes proposals only; scores and the target are exact for every w. Found by the auditor, left as it is.

## Checks (24 December)
- **Same as the patched code: PASS.** 40 open sets (20 family, 10 nearly linear, 10 laws), no deadline, rule committed before the run (one set had been tried). w = 1/2 against 5e8678d607530715 and w = W0 (.1154, not the rounded .115) against the combined candidate: the same equation in 40 of 40 and 40 of 40, log posterior within 4e-15, the same constants and number of scored states. results/main_next/.
- The first run ran out of memory at 8 GB per fit (4 at a time on 15 GB). 11 sets were done at 8 GB, the other 29 at 3 GB, always the same in all four arms of a set. The check script with that setting is in results/main_next/; the one inside the patch is the version before it, so that the hash of the patch stays.
- **Existing tests pass:** the six of check_v2, check_linear_only, check_split (now with w = W0, the prior it compares with), sanity 80 of 80, check_deadline 5 runs (no wrong prior, answer = refit, 4 of 5 past the deadline by .04 to 1 s), check_finite equal to the stored rows in 13 of 14 parts. Not run: its part "wide" (needs jax); check_merge20 (compares with answers under the old prior).
- By the auditor: four callers of bits without w (one of them found here), fixed; 30 driver fits against the tested code, the same equation in all but one that was cut by the clock.
