# Plan: fair test on new laws with a linear term

**Question.** Does the final version recover `law + b x1` more often than PySR (length pick), Operon and BMS, on laws nobody has tuned on? The fair_term suite cannot answer this: the factor screen was designed and selected on its 40 laws.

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
- Without that variable the code refuses every seed outside the debug block, and always refuses 900,000 and above. Drawing takes about 75 minutes on 4 cores. **The real block has not been drawn.** Nobody runs a method on it before the owner has approved the final model.
