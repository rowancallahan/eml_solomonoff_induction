# The three candidate changes together: search (combined.patch, search-additive be9cfad8), "many small effects" (dense4.patch), w = 1/2 (prior_w.patch, mild-symbolic, blob dccf4ad1)

Nothing here adopts anything. Development sets only: 810,000-810,199 (a short law) and 840,000-840,099 (many small effects), y as drawn.

**Fixed before any fit.** Both values of w on this host in turn, 4 parts of 75 sets, one host factor per part for both, 120 reference seconds, 3 fits side by side. w = .115 is THETA=[0,0,1,1], w = 1/2 is THETA=[0,0.5,1,1] in prior_w.patch.
1. The patches apply together, and `patches/check_dense4.py` passes at w = .115 against the combined candidate to the bit. If only rounding differs (prior_w.patch adds the same terms in another order), that is reported as such, with its size: not "to the bit".
2. MARK: with w = 1/2 the share of true sentences above 5, 10 and 20 nats is within .05 of the number now printed (.78, .82, .85). Fewer than 20 sets above a lead: open.
3. Described, no mark: how often the winner changes, how often the equation changes, error against the truth of the equation and of the winner, both blocks apart, with the posterior of the improvement. The same fits at w = .115 on another host (results/dense3/log0-runner-7.jsonl) show how much changes by the clock alone.

Report: `python together_report.py`, once, when all 600 rows are there.

# Results (600 fits, all finished; graded once)

1. **Patches apply; check passed at w = .115**, largest difference to the combined candidate 0.0 (I had expected rounding).
2. **MARK NOT MET, at all three leads.** With w = 1/2 the sentence is true more often than printed: the printed shares are too low, on the safe side, but wrong.
3. The winner changes in 22 of 300 sets, always from "many small effects" to the equation, 16 of them where a short law is the truth.

| lead above, nats | printed | w = 1/2: dense / sparse sets | share true [80%] | mark | w = .115 here | share true [80%] | difference [80%] |
|---|---|---|---|---|---|---|---|
| 0 | 0.71 | 70 / 36 | 0.80 [0.76, 0.83] |  | 76 / 52 | 0.75 [0.71, 0.78] | 0.05 [0.03, 0.07] |
| 5 | 0.78 | 53 / 16 | 0.87 [0.83, 0.91] | NOT MET | 58 / 29 | 0.80 [0.76, 0.84] | 0.07 [0.04, 0.10] |
| 10 | 0.82 | 44 / 9 | 0.91 [0.87, 0.94] | NOT MET | 49 / 17 | 0.85 [0.81, 0.89] | 0.06 [0.03, 0.08] |
| 20 | 0.85 | 31 / 3 | 0.95 [0.92, 0.98] | NOT MET | 40 / 10 | 0.89 [0.85, 0.93] | 0.06 [0.03, 0.10] |
| 30 | 0.90 | 25 / 0 | 1.00 [1.00, 1.00] |  | 29 / 4 | 0.94 [0.89, 0.97] | 0.06 [0.03, 0.11] |
| 50 | 0.90 | 15 / 0 | 1.00 [1.00, 1.00] |  | 21 / 2 | 0.95 [0.91, 0.99] | 0.05 [0.01, 0.09] |

| error against the truth, w = .115 -> 1/2 | short law (200) | many small effects (100) |
|---|---|---|
| equation | .177 -> .150, gain +.027 (95% +.017 to +.041) | .597 -> .567, gain +.030 (+.020 to +.043) |
| the winner | .159 -> .144, gain +.014 (+.007 to +.025) | .386 -> .382, gain +.004 (-.003 to +.012) |
| equation better / worse by > .01, sets | 41 / 4 | 33 / 0 |
| equation differs, sets | 59 | 41 |

- **The same fits at w = .115 on another host give the same errors in all 300 sets** (evidence within .3 nats), so the changes come from w and not from the clock.
- With w = 1/2, "many small effects" leads on 36 of 200 sets with a short law, not 52. The sentence "52 of 200" in dense4.patch is therefore wrong for the new default, and so are the shares.
- **Not measured: the log scale at w = 1/2.** The printed shares are the lower of the two scales, so new numbers need that run too (300 fits, LOG=1). Until then the line should not be printed with w = 1/2.
- Weak point: these sets are drawn with mostly linear terms, which is what w = 1/2 favours. The gain says nothing about laws without plain inputs.
- patches/dense5.patch: the same changed lines as dense4.patch on a331ec8 + synthesis' main_next.patch (blob a3a784c7), where dense4.patch fails on one line of context. Its shares are still the old ones.

# New shares for w = 1/2: rule, before any fit on the log scale

Runs: `patches/log_half.sh`, 300 sets, y -> exp(y), default version a331ec8 + main_next.patch + dense5.patch. Normal scale: results/together/half.jsonl, already seen (.80 / .87 / .91 / .95 / 1.00 / 1.00).
- Share above a lead t = D / (D + E), D = part of the 100 dense sets with a lead above t, E = the same of the 200 sparse sets (1 : 1).
- Printed: the lower of the two scales, rounded to .01, at t = 0, 5, 10, 20, 30, 50, as now. New: a lead passed by fewer than 20 of the 300 sets on a scale takes that scale's share at the next lower lead (on the normal scale: 50), and nothing above .95 is printed, because 25 sets cannot show more.
- "A short law gave this answer too": the number of the 200 sparse sets with a lead above 0, per scale (normal: 36).
- These sets make the numbers, so they cannot also confirm them. Confirmation needs a fresh block.
- **Half 1 of the log scale was started twice** (24 December, before any row was read): host log-2 was too slow (factor 4.33, 69 of 150 rows in two hours). Host log-1 fits half 1 again from the start and only that file counts; the partial rows of log-2 are not used.
- After the auditor's reading: dense6.patch prints shares and counts only at the default w AND equal prior odds, otherwise "A short law may still be true."; they are called estimated, not checked.

# New shares, result (24 December; rows of log-1 at 14f7c893 and 5dca1fab, graded once by shares_report.py)

| lead above, nats | normal: dense of 100, sparse of 200 | share | ln y: dense of 100, sparse of 200 | share | printed now | printed before |
|---|---|---|---|---|---|---|
| 0 | 70, 36 | .795 | 72, 39 | .787 | .79 | .71 |
| 5 | 53, 16 | .869 | 54, 20 | .844 | .84 | .78 |
| 10 | 44, 9 | .907 | 45, 10 | .900 | .90 | .82 |
| 20 | 31, 3 | .954 | 33, 6 | .917 | .92 | .85 |
| 30 | 25, 0 | 1.000 | 26, 4 | .929 | .93 | .90 |
| 50 | 15, 0 | (1.000) | 17, 2 | .944, 19 sets: takes .929 | .93 | .90 |

- The ln y scale sets every number. Sets with a short law where the line leads: 36 (normal), 39 (ln y) of 200.
- Error of the equation -> of the winner on ln y: short law .174 -> .158, many small effects .600 -> .386.
- patches/dense6.patch = dense5.patch with these numbers and the condition for printing them; model.py, infer.py, icept.py and graph_eml.py have the same hashes as before. It applies on a331ec8 + main_next.patch; check_dense4.py on it passed: both results of fit equal to those without the line, difference 0.0, on its three test sets.
- **The numbers are made on these sets, not confirmed on fresh ones.** Above 30 nats they rest on 30 sets.
- Half 1 on log-1 was made in three parts, two of them ended by a worker killed for memory; all 150 seeds are there once, host factors 1.971, 1.401, 1.569.

# dense7.patch (24 December): text only

The fresh block of the auditor met its mark (grid-audit d2cc75b, notes/shares_block.md): 300 fresh sets, on both scales; on ln y above 10 nats by .001 (.85 found, .90 printed, limit .85). By the rule the shares stay and the counts become the higher of the two blocks: 38 (y) and 46 (ln y) of 200. "Held" means at least the printed share minus .05; on ln y the printed shares are probably a few points too high for leads below 20 nats.
- dense7.patch = dense6.patch with these counts, "about" before the share, the comment beside RIGHT, and odds as a plain number of two digits ("about 130 : 1", before "1.3e+02"; tried on 200,001 leads: same value, never an exponent, never longer). Three lines differ. For a331ec8 + main_next.patch; hashes in dense7.sha256 (only bench_unified.py is new).
- patches/same7.py, 6 sets, once with each patch: equation, noise model, constants, score, evidence, number of scored graphs and lead equal to the last digit.
- Not merged; the line is the owner's decision.
- Final dense7.patch (bbc55adf) read and rebuilt by the auditor, no objection.
- **Open, to be changed together with a merge, not before:** the odds are too sure of themselves (130 : 1 would mean 99%, the share there is about 79%). Text proposed by the auditor, after the share: "Go by this share, not by the odds: they are too sure."
