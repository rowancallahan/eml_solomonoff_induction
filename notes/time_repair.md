# Repair: no step of a fit runs far past the time limit
**Result, 25 December: PASSED, all marks met. Claim: answers in time more often. Better equations are not claimed.** Details at the end.

Why: notes/time_patch.md, RESULT. All 8 late answers of main-next on 200 open laws (1,800 rows) came from preparing the second chains, which does not look at the clock. This is a repair of the default, not a new method. It has no tuned number, and there was no choice between versions.

## The patch (notes/time_C.patch, 9 lines new or changed)
1. **`Model.build`:** past the deadline it stops between two blocks of candidates and keeps the pool that exists, as it already did after the library step. The first pool of a fit is always built.
2. **Adopting** (states found by peel become states of the chains): the best state and the best finite one always, the others (30 best) only while there is time. Before, all 30 were fitted again even past the deadline.

It applies on main_next.patch, on main_next + dense7 and on the new default main_next2.patch (synthesis 28a78f67):
| on | infer.py before | infer.py after |
|---|---|---|
| main_next | 2721ab422384 | ed91880737e6 |
| **main_next2** (tested) | 91cc316f8815 | 5e8f56a09b37 |

model.py and bench_unified.py are not touched. **Left out:** "skipped for lack of time is not remembered as impossible". In the default the deadline of a fit never moves, so what was too late once stays too late; without parts of the time that repair does nothing.

## Every step that can run past the deadline (diag/time_steps.py; share of the limit, 110 reference s)
Default main-next: 40 open laws at 1,800 rows that had been late or over 1.03 in any version, 12 sets at 300 rows, 12 family sets (the longest). With the patch: the same 40 and 12 family sets. One run each; seconds depend on the host.
| step | default, longest | with the patch, longest | |
|---|---|---|---|
| preparing the second chains (`build`) | **35%** | below .3% | repaired; the first pool of a fit has no check and needs none: early and short |
| adopting: fits after the deadline | **23%** (seen in a first version without point 2) | 7%, all fits after the deadline together | repaired |
| one chain move `deep` (many inputs) | **12%** | 9% | **not repaired**: one move is not interrupted. Just below the 13% that count as late: a late answer of the repaired version may come from here. That is no failure of the repair, but it counts |
| `Peel.local` | 5% | 5% | one round over the nodes of an equation, no check |
| last steps: finiteness, intercept test | 1% | 1% | limited to 2% of the limit |
| `Peel.clean`, `Peel.peel`, library, choice of inputs | 1% | 1% | checks exist |
| many small effects (`dense`, new default) | - | below .3% | one thin SVD of the N x p inputs; not measured above 1,800 rows |

Late (over 125 s) among the 40 laws: default 4 (longest 135% of the limit), with the patch **0** (longest 107%).

## Checks
- No limit: 13 of 13 sets the same as main_next2 in score, equation, coefficients, logZ, mass and number of states (`time_check_C.py same`).
- `build` and `adopt` of diag/time_check_C.py fail on main_next2 and pass with the patch.
- `clock`: the time runs out at the first, middle and last call of each of the 26 places that look at the clock (72 jumps per set): no crash, a finite answer. All passed: 3 inputs (72 jumps), 14 inputs (72, the last ones run by a second process to save time), counts (60 jumps at 25 places).
- The auditor's own test (grid-audit 05b4625, audit/build_cut.py): 19 fits cut inside the second preparation, which took 37 to 86 s: 18 ended within .3 s of the deadline, one after 1.0 s

## The test: marks, written before any fit on the closed laws
| block | sets | versions |
|---|---|---|
| time1800 | the 200 closed laws (870,800-871,066), 1,800 rows | a331ec8 (report), main_next2, repaired |
| at the limit | 87 open sets at which main-next used over 98% of its limit in the last test: 50 of the 200 laws at 300 rows, 37 of the 400 family sets (11 with more inputs than rows) | main_next2, repaired |

774 fits, limit 120. **Why not all sets at 300 rows and all family sets:** the patch acts only once the limit is reached; else both versions do the same work and give the same answer (first check). The other 513 sets would add only equal pairs. VaSST is left out: the repair does not aim at that loss, and the stated limit for large laws stays.

Late = after 125 reference seconds. "Not worse": lower end of the 80% interval for right answers above -3 points; upper end of the rise in squared error below .01.
| mark | |
|---|---|
| **1 fewer late answers** (1,800 rows, against main_next2) | whole 80% interval of the change below 0, and at most half as many. Expected: 4 to 8 of 200 in the default, 0 to 2 repaired; 4 against 0, or 6 against 1, meets it. Fewer than 3 in the default: not testable |
| 2 no harm, late = failure | right and error not worse than main_next2 |
| 3 no harm, equation alone | the same |
| 4 the 87 sets, late = failure | at most 2 right answers fewer, not more late answers |

Each mark: met, harm shown or not shown (as before). **All met = passed**, and the claim is only "answers in time more often"; better equations are not claimed. Harm shown anywhere = not passed. Mark 1 not testable and no harm = to the owner as that. Against a331ec8: reported by both readings, no mark. Crashed fits are wrong, with error 1, and listed; over 1% in any version stops the test. No second test on these laws; the 300-row version of them stays unused but counts as opened.
**Reported beside mark 1, without a mark:** answers over 103% of the limit and the longest, both versions (last test: 29 of 200 over 103%). **Beside mark 4:** how many of the 87 sets reach the limit this time; on faster or slower hosts it differs.

**Chance to pass marks 1 to 3** (diag/repair_power.py): 
| late: default / repaired | all three |
|---|---|
| 4% / 4%, no effect | 11% |
| 2% / .5% | 54% |
| 3% / .5% | 77% |
| 3% / 1% | 59% |
| 4% / .5% | 92% |
| 4% / 1% | 74% |

The simulation draws late answers independently for the two versions. Mark 4 is not in it: with the same answers it is met, but a law on the edge can turn by chance.

## RESULT (graded once, 25 December, with the frozen script; rows fixed in c4a4e9b2 before the truths were released, grid-audit f2c4d320)
774 of 774 fits, none crashed. results/time_repair/.
| 200 closed laws, 1,800 rows | a331ec8 | main_next2 | repaired |
|---|---|---|---|
| late answers | 10 | 5 | **0** |
| over 103% of the limit / longest | 25 / 123% | 27 / 123% | 13 / 108% |
| right, late = failure | 124 | 133 | 133 |
| right by the equation | 126 | 135 | 133 |
| squared error, late = failure | .0663 | .0307 | .0068 |
| squared error by the equation | .0189 | .0068 | .0068 |

| mark | | 80% interval |
|---|---|---|
| 1 fewer late answers | **met**: 5 -> 0 | -4.1 to -1.1 points |
| 2 no harm, late = failure: right | **met**: 133 -> 133 | -1.3 to +1.4 points |
| 2 ... error | **met**: .0307 -> .0068 | -.0380 to -.0117 |
| 3 no harm, equation alone: right | **met**: 135 -> 133 | -2.1 to -0.1 points |
| 3 ... error | **met**: equal | 0 to 0 |
| 4 the 87 sets | **met**: right 52 -> 53, late 1 -> 0 | |

- **The two laws lost by the equation alone** (870915, 871066): the interval lies just below 0, so it is said here. The default solved them in 100 and 111 s, both in time, so the loss is not a cut overrun. Up to the deadline both versions run the same code; different speed from run to run is the reason, tested afterwards (below). Scores over 1 nat lower: 9 laws, higher: 6. The same equation to the last digit: 170 of 200.
- The whole gain in error comes from late answers that no longer count as failures.
- Of the 87 sets the default reached the limit in 70 this time (40 at 300 rows, 30 family sets), the repaired version in 71.
- Report, no mark: the repaired version against a331ec8 has 133 against 124 right (+4.5 points [+0.8, +8.3]), by the equation 133 against 126 (+3.5 [-0.2, +7.2]).
- Course of the runs: 20 parts on 10 hosts. Repeated because of drift: parts 0, 14, 16, 19 once; part 9 twice on one host, then on another. Two runners saw a few progress lines (status and seconds) of parts 8 and 16. The first call of the grader stopped before grading on a relative path; nothing in the script was changed.

### The two lost laws, tested after the grading (diagnosis; changes no mark; diag/two_laws.sh, results/time_repair/two_laws.jsonl)
One fit at a time on one host, the versions in turn, the limit of the test (host factor 1.24 before, 1.04 after: the limit was somewhat generous at the end), then once without a limit.
| | main_next2, 3 runs | repaired, 3 runs | without a limit, both |
|---|---|---|---|
| 870915 | right, right, right | right, right, right | right, 103 s, same score |
| 871066 | wrong, wrong, wrong | wrong, wrong, wrong | right, 221 and 212 s, same score |

In the same conditions the two versions give the same answer every time. Both laws lie at the edge of the limit: in the test the second chains of 870915 ended 23 s before the deadline in the default and at the deadline in the repaired version; 871066 needs about 1.5 times the limit, and the default found it once by luck of speed. The repair did not lose them.
