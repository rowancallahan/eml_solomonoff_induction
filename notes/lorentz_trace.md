# Why main-next loses the Lorentz force: diagnosis on one set (FCE/0.0/2), no fix, nothing tuned
Law x1 (x2 + x3 x4 sin x5), 1,800 rows, no noise, 200 s. diag/lorentz_trace.py, output in results/lorentz/. a331ec8 right, main-next wrong, as in the comparison.

**Cause: the sine scan. Its result takes the place of the chains' state in the list of starts of peel, is improved first, and uses the time of all others.**

| | a331ec8 | main-next |
|---|---|---|
| chains | 0.6 s, 8 inputs and products, lp -6362 | 0.3 s, the same, lp -6359 |
| sine scan | - | 0.4 - 40 s: 9 roots, 5 of them sines, 12 free constants, lp -2292 |
| first start improved (climb) | the chains' state, 16 - 40 s; **law at 24.1 s** | the scan's sum, 50 - 200 s, lp -1882 at the end |
| the other three starts | 40 - 200 s | 3 s together, after the limit |

- The step that finds the law in a331ec8: first round of climb on the chains' state, a move given the other roots. That state has no free constant (.002 s per exact fit). The scan's sum costs .2 s per fit, 100 times more.
- In main-next the chains' state is not improved at all: peel takes `max(new, P.pursue())`, the better of the two, not both.

## Each start alone, up to 400 s of climb (main-next)
| start | law found | climb took |
|---|---|---|
| chains' state (dropped in main-next) | yes | 16 s |
| pilot with linear part | yes | 24 s |
| pilot, plain | yes | 39 s |
| pilot without intercept | no (lp 6 short) | 115 s |
| the scan's sum | yes | 315 s |

## One part changed at a time, 200 s
| | law |
|---|---|
| main-next with the old share w = .115 | no |
| combined candidate (old share) | no |
| ... without the scan | **yes, at 19.8 s** |
| ... without keep-best-finite | no |
| ... without cheapest tree | no |
| main-next with 1,200 s | yes, at 448 s |

So neither the prior share, nor keep-best-finite, nor the proposal pool. (The 1,200 s run found the law and then stopped on an error of the trace script, since repaired.)

## Special to this law?
- **Second set, CPE/0.0/2 (potential energy), limit 300 s on a host 1.57 times slower, two at a time:** with the scan 24 s of scan and 221 s for its first start, wrong; without the scan right. Same cause.
- All 13 lost FCE and CPE sets have 3 to 8 sines or cosines in the wrong answer. The CL losses are something else (the prior, see the plan of mild-symbolic).
- **The replacement is general, the starvation is not.** On the 12 lowest open development laws (300 rows, 2 - 4 inputs; diag/scan_start.py) the scan pushed the chains' state out in 10 of 12, but its start took at most 28% of the limit and every start was improved. Consistent with 137 -> 155 right and none lost on 240 such laws.
- What makes it expensive here: 1,800 rows, 5 inputs, and a law that is large and not a sum of sines, so that the scan keeps gaining by adding waves. Expected wherever fits are slow; how often is not measured. Our tests used 300 rows, so they could not show it.
- Limits: one set traced fully, one more checked, one seed each. The starts and switches ran two at a time.

## The defect, apart from any tuning
1. A start is replaced where one should be added. The comment beside the code says why every start is to be improved ("the way to the truth can start at the second best").
2. The starts are improved one after the other without a share of the time, so the first can use all of it. This was so before; the scan made it matter.

## How to test a repair on other laws (not done)
- Repair to test: keep the chains' state, add the scan's result as one more start, improve it last. No new number to choose. A time share per start would be a second, separate change.
- Laws: open development laws drawn again at 1,800 rows (same rule, no VaSST equation), at the usual limit; and the usual 300 rows as the check for harm, above all on laws with sin / cos, where the scan brought its gain.
- Limits before the run: more right at 1,800 rows, none lost net at 300. Then the VaSST sets once, as a report, not as a test.
