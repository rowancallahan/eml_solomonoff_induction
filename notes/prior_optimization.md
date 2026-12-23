# Optimization of the prior: plan (for the auditor's check; nothing but the present point has been evaluated)

**Start point:** the candidate after the frequency-grid test, whatever its outcome (a331ec8, or a331ec8 + adopted patches). Code: `opt_prior.py`.

**Knobs** (each a proper prior for every value; present value = first point)
| knob | meaning | range, scale | now | lower price for |
|---|---|---|---|---|
| t | K roots: geometric(q), q ~ Beta(1/t, 1/t); t -> 0 is 2^-(K+1), t = 1 is 1/((K+1)(K+2)) | 0 to 1, linear | 0 | many roots |
| w | prior share of plain inputs among the roots, spread evenly over the p inputs; the grammar without them gets 1 - w | .115 to .9, logit | .115 | plain inputs, against symbols |
| s | operator bits x s, Kraft sum normalised again | .7 to 1.4, log | 1 | symbols inside a root |
| c | g = c N in Zellner's prior | 1/16 to 4, log | 1 | every coefficient and constant |
t, w and c all lower the price of a linear term, so a ridge of equally good settings is likely; that is why the round-value rule below is needed.

**Data:** 810,000-810,199 (L, M, N as drawn; all seen before) and, as a guard, the 205 laws without sin / cos of 850,000-850,359. Every setting on the same sets, paired with the start point. 810,300-810,499 are in no code here, not for timing either. (810,200-810,299 went to the frequency-grid test, so they can't serve as the final block.)

**Objective:** J = improvement in squared error / A + improvement in right answers / .03, means over the 200 family sets; A = the owner's minimum amount for error, max(.01, 10% of the gap between our base and the leader on the same sets), one number fixed from the final rival table before the start.
**Constraints** (posterior mean): false symbolic terms per L set <= .05; median time <= +10%; laws: error not worse by more than .01, right answers by not more than 3 points.

**Two fidelities**
- Cheap: the saved states (up to 2,000 per set) ranked again, the first one graded. One point takes milliseconds plus the grading of new first states; so 1,024 Sobol points, not 40. It cannot see states the search never visited; that is worst for prices far below the present ones.
- Full: the search run under the new prior, all 405 data sets, paired. At most 6 settings.
- Surrogate: J_full(u) = GP1(u) + GP2(u), Matern 5/2 with a length scale per knob. GP1 is fitted to the cheap values, GP2 to full minus cheap at the full points and at the present point (0 there). Known noise = variance of the paired mean over data sets (Bayesian bootstrap). Constraints: the same two-level model for each quantity.
- Caveat: the noise is shared between settings, because they use the same sets. The surrogate treats it as independent, so its spread is approximate; the chosen gain is optimistic in any case and only the final block counts.

**Next full point:** largest expected gain over the best posterior mean so far, among points whose constraints hold in posterior mean.
**Stop:** after 6 full points, or when the largest expected gain is below .25 (a quarter of one minimum amount). About 90 min per full point on one host, 23 min on four.

**Choice:** the point with the best posterior mean of J, not the best observed. All settings within .5 of it count as equal; of those, the one with the fewest knobs changed, then round values nearest to the present prior. If the present prior is among them: result "flat", nothing goes to the final block.

**Final block, once:** the chosen setting against the start point on 810,300-810,499 (200 sets, not looked at by anyone in this project as far as I know). Verdict by posterior.py, 80% interval, tau as for own variants: adoptable if the interval lies above the minimum amount for at least one goal and the other goal is not BEHIND. Reported whatever comes out. Adoption is the owner's decision, since it is a prior.

**To be reported:** number of points, all full points with cheap value beside them, the surrogate at the present point, the four one-dimensional profiles, and L / M / N separately.

## Approved by the auditor (23 December, 06:40 UTC) with conditions; amendments, before any new point
1. A, the start point's commit and the sha256 of opt_prior.py are committed before the first cheap point, not only before the full runs.
2. Each full point: start point and setting on the same host, set by set in turn. This doubles the cost of a single point, so full points come in up to 3 rounds of 2 settings, all three arms in turn; the second setting of a round is chosen with the first one's value set to its posterior mean. Still at most 6.
3. Reported beside the objective, not part of it: squared error on the L sets of the final block; the chosen setting once on the dense development block 840,000-840,099 (grid-audit 9d3523c).
Final block 810,300-810,499 confirmed as unused by the auditor.
Agreed with the auditor on the rounds: the order of the three arms rotates from set to set; time is judged within the round, against that round's start point; the start point's error and right answers are pooled over rounds only where its equations are identical, otherwise the same round's are used.

Full runs: `opt_run.py` with notes/patches/prior_knobs.patch (checked: at the present prior the same scores as a331ec8 on 4 family sets, one of them cut by the clock and then equal in the rerun; at two other settings, on toy data, the same scores as opt_prior.py to 1e-13). The nested choice "with or without intercept" keeps g = N for every c.
Laws (guard): the public file has no noiseless test points, so error and right answers are taken at the 300 given inputs against the published law (its signal / noise ratio reproduces the published one: median ratio .99, .72 to 1.19). In-sample, hence lenient; a guard, not a result.

## Fixed before the first cheap point (23 December, 07:55 UTC)
- Start point: a331ec8 (the frequency grid did not pass). Its saved states: results/mild_states.jsonl.gz (400 best per family set); the laws' states are being made now, at the present prior only.
- A = .01. Ours .1817 on 810,000-810,099; leader spike-and-slab library, own fit, .1712. Operon's declared pick (.1838 on 90 sets) would be at .1654 if the 10 missing sets had error 0; so 10% of the gap stays below .01 whatever they bring.
- opt_prior.py sha256 8371c93e768c1e40475c3183f31fb81abf6aec35860eabb63d67715a5c6a98a8

## Cheap surface, family sets (08:00 UTC; results/cheap_family.pkl; development, sets seen before; the laws' guard still missing)
1,024 points + the present prior; 509 states graded. Error .1774 -> .149, right 134 -> 148 of 200, false symbolic terms per L set .03 -> 0, others .20 -> .11 at the best points. w does it: with w alone raised (surrogate), J is 2.1 at .2, 3.8 at 1/3, 4.6 at .5, 4.6 at .6, 4.0 at .9; t, s and c alone stay within +-.4, except c = 1/16 (-5.5). The surface is flat for w from about .45 up. Best point by posterior mean 5.1, so w = .5 alone counts as equal within the .5 rule or is just at its edge (4.57 +- 2.1).

## Hidden mild terms on the cheap surface (results/prior_w_mild.txt), w alone, 200 family sets
now (.115) -> 1/2: found 79 -> 78 of 112 (1 gained, 2 lost), on M sets with k >= 2 54 -> 54 of 86; < 2% 2 -> 3 of 9, 2-10% 24 -> 24 of 38, > 10% 53 -> 51 of 65. Error .1774 -> .1506 (L .170 -> .132, M .200 -> .183), right 134 -> 143. At .8: found 75.

## Is w the change of arm C (three-arm test, failed on nearly linear laws, +14.7%)?
Same direction, not the same prior. C priced the linear part by 1/((k+1)(k+2)) / C(p, k): discount about 1.8 nats for the first plain input and growing with their number, symbolic roots unchanged. w = 1/2 gives 1.47 nats per plain input whatever their number, paid for by .57 nats on every symbolic root. For ONE term, x against ln(x), w = 1/2 moves the balance by 2.04 nats, slightly MORE than C. So the nearly linear laws are the critical guard.

## Added after the cheap family surface and before any full run (coordinator's order)
- Guard 2: 96 nearly linear laws of the three-arm test's generator, 764,048-764,143 (the first 48 were used in prior_test.py, the others are new). Limits as there: error in range at most 2% higher, right answers not down by more than 1 per 48.
- Full runs: w = 1/2 with t, s, c at their present values, and at most one other point. No finer tuning.
- Approved by the auditor (08:00 UTC; proposed after the cheap family surface, before any full run and before the guards): the second point of a round is the setting the choice rule would pick at that moment. If it has been run already, the next-largest expected gain takes its place. The final choice must have had a full run.
- To be reported from the full runs beside false symbolic terms: false LINEAR terms on the L sets and results on the N < p sets, because the cheap surface cannot show inputs that only a search under the new prior would add.
- Open with the owner: whether a choice between own variants needs the whole 80% interval above the amount, or above 0 with the best estimate at least the amount. Until then the strict form counts.
- Seeds for the combined search candidate: 811,000-811,499 (auditor), family.py sha256 1eaa588adf78919b; no run before the owner's answer.

## Guard limits, settled before any guard value exists (08:03 UTC; no state of guard 2 has reached me, no law has been ranked under another prior)
Both guards (205 laws; 96 nearly linear laws), setting against present prior, paired:
- Error: the 80% interval of the loss (posterior.py) stays below .01, absolute, capped relative error, in range AND in extrapolation. Replaces "at most 2% higher", which is reported beside it, labelled as the old limit: the present error on these laws is so small that 2% is about .0002.
- Right answers: not down by more than 1 per 48 (so 2 of 96; 4 of 205).
If right answers fail at w = 1/2: 1/4 and 1/3 on the cheap values, with what each buys. The choice between them is the owner's.
- The laws are graded on 2,000 own points inside the generator's range (.5 to 5) and 2,000 beyond it (5 to 7.5), against the published law without noise. This replaces the in-sample guard described above; changed before any value under another prior. (Commit d981527 has a broken opt_run.py: a half-finished edit of mine; nothing was run with it.)

## Plan: the curve over a stated belief (owner's framing; cheap values only; runs after the guards' values for fixed w)
- w in .02, .05, .115 (now), .25, .33, .5, .67, .8, .9, .95, .98 and 1 (plain inputs only). Other knobs as now. Scripts: opt_round.py, opt_curve.py.
- (1) One line per kind of data (L, M, N, 205 laws, nearly linear laws): error, extrapolation, right equations, hidden mild terms found, false symbolic and false linear terms. Reading fixed beforehand: a trade-off exists if the best w differs between kinds by more than the minimum amounts (.01 in error or 3 points in right answers against the best common w). If one w is within these amounts of the best for every kind, there is no curve to show and we say so.
- (2) Same by N (<= 100, 101-200, > 200) and noise (.1, .3, 1.0), with the share of sets whose answer changes at all. A stated prior must fade: the share of changed answers should fall with N and rise with noise. If not, stop and look for the fault.
- (3) Cost of a wrong statement: .9 on the 205 laws and on N; .1 on L; against the best value there.
- Limits: saved states come from a search under the present prior, so both ends of the curve are too flat rather than too steep; at w = 1 a set without a purely linear saved state keeps its first state, and these sets are counted. No default is chosen from these curves.

## Plan, step after the one-dimensional curve: does a second knob matter, given w? (owner's question; written before any value of the curve or the guards)
- Given w at its best value for that kind of data (from the curve), one second knob at a time: s = scale of all operator prices in .5, .7, 1, 1.4, 2; d = extra price of sin and cos in -2, -1, 0, 1, 2 bits. Each with the Kraft sum normalised again, so every setting stays a proper prior. Script: opt_second.py.
- Separately for L, M, N, the 205 laws, the nearly linear laws, and the 155 laws with sin / cos among the 360 once their states exist (they don't yet; without them d can hardly be judged, because the 205 have no sin or cos).
- It matters for a kind of data if the gain is more than .01 in error or 3 points in right answers, where the value is chosen on one half of the sets and the gain measured on the other half, both ways, averaged over 200 random splits. Without that, choosing the best of 5 on the same sets always shows a gain.
- Not answerable on the family sets alone: they were built from linear and mild terms and never vary depth.

## Guard 2, nearly linear laws (96; 08:46 UTC; results/guard_near.txt; cheap values): w = 1/2 FAILS
Present prior: 66 right, extrapolation error .0160. Limits: right not down by more than 2, upper end of the 80% interval of the loss < .01 in range and in extrapolation.
| w | right | loss in range, upper end | loss in extrapolation, 80% interval | verdict |
|---|---|---|---|---|
| 1/4 | 64 (0 gained, 2 lost) | .0000 | +.0059 [.0020, .0102] | right passes, extrapolation FAILS narrowly |
| 1/3 | 63 (-3) | .0002 | +.0065 [.0025, .0108] | both FAIL |
| 1/2 | 62 (-4) | .0002 | +.0075 [.0034, .0118] | both FAIL |
At 1/2 11 of 96 answers change; the 4 lost laws are sqrt(x) -> x (3) and sqrt(x2^2 + x4^2) -> x2 + x4 (three of the four have N = 100; results/guard_near.json). No value between is tried: the limits decide, not a search for a w that just passes.

### Runner-up on the nearly linear laws (results/guard_near_runnerup.txt, saved states)
At w = 1/2 all 4 lost laws have the truth as the SECOND state: shares .36, .13, .12, .11, 0.5 to 2.0 nats behind; the line has .57 to .83. Truth among the first two: 70 of 96 now, 70 at w = 1/2; among the first three 73 and 71. The other 7 changed answers were wrong before as well (truth 4th to 22nd, or not found).

## Curve over w, family sets and nearly linear laws (cheap values; results/curve_w_family_near.txt; the 205 laws still missing)
- Reading 1 (is there a trade-off): YES on these data, a modest one. No w is within .01 / 3 points of the best for every kind: L wants .67 and up (error .129 against .170 now), M .5 to .8, the nearly linear laws .115 or less (66 right against 62 at .5 and 60 at .8). The nearest common values: .5 misses on the nearly linear laws (-4.2 points), .33 on M (.013) and on the nearly linear laws (-3.1 points).
- One-sided: .02 and .05 are better than now nowhere, except one more hidden term (64 against 63). Stating "mostly non-linear" gains nothing here; the 205 laws have to show whether it does there.
- Plain inputs only (w = 1): L .128, but M .228 and N .559; hidden terms cannot be found.
- Reading 2 (does it fade): with noise as it should (changed answers at .5 on L: .21, .25, .46 for noise .1, .3, 1.0). With N NOT as written: .21, .33, .27 for N <= 100, 101-200, > 200 (L and M). Looked for the fault: the family has N >= 4 k, so larger sets have more terms (13.3 against 6.5) and more borderline ones (2.7 against 1.6). With p, noise and number of terms in the regression, the coefficient of log N is -.54 +- .30: it fades. The error it moves also falls (.032, .037, .019). Effects are log-uniform, so about the same number of terms is borderline at every N; that is why the count of changed answers hardly falls. Explained after the fact; a clean test needs the same data sets cut to smaller N.

## Clean test: does a stated belief fade with N, within a data set? (written before any fit on cut sets; runs after the laws with sin / cos)
Data: the first 20 L or M sets of 810,000-810,199 with N >= 300 and at most 8 linear terms, each with N, N/2 and N/4 rows (blocks cut1, cut2, cut4 of opt_run.py; the first rows; same law, noise and test points). States made at the present prior, then ranked again.
Measure 1: answer at w = .05 differs from the answer at w = .8 (a wide contrast: at 1/2 against now only about a quarter of the sets change, too few in 20). Measure 2: difference of their errors, |e(.05) - e(.8)|, mean.
Expectation: both fall from N/4 to N. Passed if measure 2 falls at both steps and measure 1 is not higher at N than at N/4.
What I expect less firmly: measure 1 may fall only a little. A belief moves the odds of a term by a constant whatever N (from .05 to .8: a plain term 2.8 nats cheaper, a symbolic one 1.6 dearer); effects are log-uniform here, so new weak terms become borderline as N grows while the old ones become clear. A constant share of changed answers with falling error would therefore not be a fault; I would report it as "does not fade in the choice of terms, fades in what it costs".

## Guard 1, the 205 laws (results/guard_laws.txt, curve_w_laws.txt; cheap values): w = 1/4, 1/3, 1/2 PASS
At 1/2: 156 right against 154 now (2 gained, 0 lost), extrapolation .0124 against .0125. .67 and up fail in extrapolation (+.005 to +.010, upper end .010 to .016), though right answers rise to 158. So w = 1/2 passes guard 1 and fails guard 2: it stays out as a default.
Symbolic end: w = .02 loses 7 right laws and gains 1, extrapolation +.006 (fails); .05 loses 1. Neither .02 nor .05 is best for any kind of data; .02 finds one more hidden term on M (64 against 63), at worse error and fewer right equations. Useful range: from today's value to more linear. Limit: all 205 laws hold an added linear term, so a belief "no plain terms" is never true there; the 96 nearly linear laws and N hold none, and .02 gains nothing there either.
Beta(1, 1) integrated out: family .1466, 142 right, hidden terms 75 of 112 (w = 1/2: .1506, 143, 78); nearly linear laws: fails like 1/2 (62 right, +.0071); 205 laws: like 1/2. As computed: a little better in error with many linear terms, 3 hidden terms fewer. Not pursued.

## Second knob given w (results/second_knob.txt; cheap values): it does NOT matter for any kind of data
s (all operator prices, .5 to 2) and d (sin / cos -2 to +2 bits), chosen on one half and measured on the other: gain in error at most .0000, in right answers between -.6 and 0 points, on L, M, N, the 205 laws and the nearly linear laws. Open: the laws with sin / cos. Limit: saved states from one search; a prior that makes deep terms cheap could lead the search to states that are missing here.

## Figure and the rivals' own curves (figures/stated_belief.png, make_w_figure.py; 100 family sets, development)
PySR, Operon: stored fronts, member with the smallest N/2 log(mse) + a x size, a = .5 to 15 (rival_curves.py). Lasso 12 penalties, spike-and-slab 6 expected sizes (grid-linear 91c6611 and cdff84e), graded by family_grade.py.
- Operon's curve is better than both of its picks in the final table: a = 3 gives .159 / 41 right (size 120) and .168 / 36 (size 30) against .187 / 36. Against ours today (.182): improvement of ours -.023 [-.060, +.015], open. The value is stable: chosen on one half, .159 on the other; ours over w .142, ours today .182.
- Right equations: no setting of any rival exceeds 59 of 100 (spike-and-slab on x, size 20; error .199); ours 60 to 71 over w, 67 today. (68 in the final table: another run, 810043.)
- PySR best error .232 (size 120), most right 40 (size 30). Lasso .246 / 22.
- The final table stays as it is (picks declared beforehand); this note belongs beside it.

### Result of the clean test (results/cut_fade.txt; 20 sets with N, N/2, N/4 rows): NOT passed as written, by one set
Measure 1, answers that differ between w = .05 and .8: 7, 7, 8 of 20 for N/4, N/2, N (was to be not higher at N). Measure 2, mean difference of their errors: .0165, .0109, .0009: falls at both steps, as expected; but one set (810031, noise 1.0) carries most of it, without it .0017, .0019, .0010.
So the reading written down beforehand as possible applies: a stated belief does not fade in WHICH borderline terms are taken, it fades in what that costs (errors .001 apart at full N; 17 of 20 right at .05, 18 at .8). No fault in the code found or needed: the belief moves the odds by a constant.

## The 155 laws with sin / cos over w (results/curve_w_trig.txt; cheap values)
No effect worth the name: 67 right now, 67 at .02 and .05, 68 from 1/4 to .95; error .0511 at 1/2 as now, extrapolation .314 against .320. No loss at 1/2. The misses there are not a matter of w: the saved states come from a search that seldom proposes the truth (second-knob report: how often it is among them).

### Second knob on the laws with sin / cos (results/second_knob_trig.txt)
The truth is among the best 400 saved states in 81 of 155 laws; 67 of these are right now. So of the 88 misses 74 have no truth in the list (search, or a state scored too low to be kept) and 14 lose on the score. No prior ranked over these states can repair the 74.
On the 81: s does not matter (-.6 points). d, chosen on one half and measured on the other: +1.2 points at w now, +2.7 at w = 1/2; below the 3 points fixed beforehand, so it does not matter by the rule, though sin / cos 2 bits cheaper gives the most right ones (69 against 67; 71 against 68). On the nearly linear laws the same step costs 5 right laws of 66. No second knob.
