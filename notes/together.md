# The three candidate changes together: search (combined.patch, search-additive be9cfad8), "many small effects" (dense4.patch), w = 1/2 (prior_w.patch, mild-symbolic, blob dccf4ad1)

Nothing here adopts anything. Development sets only: 810,000-810,199 (a short law) and 840,000-840,099 (many small effects), y as drawn.

**Fixed before any fit.** Both values of w on this host in turn, 4 parts of 75 sets, one host factor per part for both, 120 reference seconds, 3 fits side by side. w = .115 is THETA=[0,0,1,1], w = 1/2 is THETA=[0,0.5,1,1] in prior_w.patch.
1. The patches apply together, and `patches/check_dense4.py` passes at w = .115 against the combined candidate to the bit. If only rounding differs (prior_w.patch adds the same terms in another order), that is reported as such, with its size: not "to the bit".
2. MARK: with w = 1/2 the share of true sentences above 5, 10 and 20 nats is within .05 of the number now printed (.78, .82, .85). Fewer than 20 sets above a lead: open.
3. Described, no mark: how often the winner changes, how often the equation changes, error against the truth of the equation and of the winner, both blocks apart, with the posterior of the improvement. The same fits at w = .115 on another host (results/dense3/log0-runner-7.jsonl) show how much changes by the clock alone.

Report: `python together_report.py`, once, when all 600 rows are there.
