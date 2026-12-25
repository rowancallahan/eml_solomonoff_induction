# Do older BMS results hold the lost sign? (23 December)
**No. 0 rows change because of the lost sign**, in any suite. Script: bms_sign.py (run in a checkout of grid-mae). The auditor found the same with a separate script (grid-audit, audit/bms_sign.py).

The fault: BMS writes the square of a negated term as `-(a) ** 2` and computes -(a^2); our adapters read the tree, (-a)^2.

| rows | check | rows with an equation | lost sign |
|---|---|---|---|
| random 120 s, random 600 s, linreg 120 s | raw BMS text stored: re-read as BMS computes it | 101 + 101 + 40 | 0 (no raw text has a square of a negated term) |
| wide, poisson, autofe, odd | raw text NOT stored; equation must reproduce the stored R2 of BMS's own prediction | 108 + 48 + 21 + 16 | 0 |
| SRBench 120 s (0 and 1% noise) | same | 54 + 54 | 0 |
| SRBench 600 s (0 and 1% noise) | same | 62 + 55 | 0 |
| classic, new_forms, fair_term, nguyen | NEITHER stored; BMS's constants are least-squares fits, so no sign flip may lower the training error | 240 + 210 + 120 + 36 | 0 |
| core_poly (2 files, same check) | NEITHER stored | 106 | 0 |
| real sets, 120 and 600 s | scored on BMS's own predictions, so scores cannot be affected; printed equation v prediction | 28 + 28 | 0 (largest gap 7e-14) |
| superseded: classic, new_forms, nguyen, poisson at raw 120 s, first random run, first SRBench 120 s run | as above | 98 + 193 + 36 + 48 + 101 + 108 | 0 |

**Can the last check miss one?** It finds the known case (850089) and 113 of 113 planted sign faults; one more planted fault changed the training error by under 2% and could not be seen. 17 grid rows and 3 core rows fit better (3-44%) after a free refit of all constants, but no sign flip improves any of them. Likely cause: BMS uses one constant in several places, the refit does not; not proven.
**Not checked:** the oldest files (fm_*, blgrid_*, rand_base; equations partly cut at 300-400 characters, replaced since) and breadth (its rows were not opened).

## Found on the way: other reading faults, 5 rows
results/bms_reader_corrections.jsonl (originals unchanged). Errors relative to the median's, before -> after; a failure counts as 1.

| row | cause | right | MSE in | MSE extrap. | MAE in | MAE extrap. |
|---|---|---|---|---|---|---|
| linreg p250 seed 3, 120 s | `abs(x209)` became `x209`: the adapter declares all inputs positive | no -> no | .812 -> .762 | 46.3 -> .713 | .865 -> .833 | 2.42 -> .787 |
| SRBench feynman_I_50_26, no noise, 600 s | a constant 4.9e-1015 is 0 in double precision | no -> no | 1 (failure) -> .300 | 1 -> 1 | 1 -> .642 | 1 -> 1 |
| 3 SRBench rows, 600 s | fac(z) stored as gamma(z) | no change | | | | |

The three gamma rows are already read correctly by both graders (gamma(z + 1)). Effect on suite means (errors capped at 1): linreg, 60 runs: MSE in -.0008, extrapolation -.0048; SRBench without noise at 600 s, 54 runs: MSE in -.013. No right answer changes.

**Proposals, not applied:** adapters read `t.pr(show_pow=False)`; declare inputs positive only if the data are; store BMS's raw text and training error in every row.

**Auditor's decision (03:51 UTC):** the two rows are noted in notes/grid_audit.md (grid-audit), the tables stay as they are. **Before any new BMS run, both adapter fixes are needed** (`show_pow=False`; inputs declared real, not positive, when the data have negative values): the new family has normal inputs in half of its data sets, so the lost abs() would be common there. The adapter in new_law_drive.py is still the frozen one, without the fixes.
