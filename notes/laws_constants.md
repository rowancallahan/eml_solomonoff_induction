# 50 opened laws with constants (laws_targeted.json, seeds 850000-850359): marks before the run
Fits: today's version once per law (rules_run.py, 120 s). Then the stored equations are ranked again, one rule changed at a time: (1) Cauchy(0, 5) and (0, 25) on free constants, (2) nest = 2, 4 (today 0), (3) prior on g.
Marks (coordinator): right won - lost >= +3 "better", >= 0 "no harm". Beside it the squared error on new points. Truths apart by the number of inner operators (at most 1; 2 or more), counted as `nest` counts them.
"Right" = the FORM refitted to the noiseless law fits everywhere within 1e-4 (as in our classic benchmark), not the auditor's judge, whose code needs files that are not here. The 50 laws were chosen because they have a constant inside a term: no statement about laws in general.

# Result (results/true_sampler/laws.txt; every changed answer listed there)
| rule changed | right of 50 | changed answers | won : lost | verdict | mean error (today .0203) |
|---|---|---|---|---|---|
| today | 19 | - | - | | |
| Cauchy(0, 5) on constants | 16 | 13 | **0 : 3** | **harm** | .0193 |
| Cauchy(0, 25) | 14 | 17 | **0 : 5** | **harm** | .0193 |
| nest = 2 | 19 | 6 | 0 : 0 | no harm | .0193 |
| nest = 4 | 19 | 8 | 0 : 0 | no harm | .0192 |
| prior on g | 20 | 15 | 2 : 1 | no harm | .0201 |

No change reaches "better" (+3). The differences of the mean error (.001) are about one standard error and come from 2 or 3 laws that every arm has wrong.

Truths with at most 1 inner operator (14): today 8 right; Cauchy 0 : 1, nest 0 : 0, prior on g 0 : 0. With 2 or more (36): today 11 right; Cauchy 0 : 2 and 0 : 4, **nest 0 : 0**, prior on g 2 : 1.

- **Constants:** with the test b on the open sets (0 : 1 and 1 : 2) the Cauchy prior lost 11 and won 1 right answers over both scales. Typical: x3 / (c + x1) becomes x3 / sqrt(x1). Case 7 and the second calibration showed that today's STATED share of such equations is too high; they do not show that the answer is wrong. **Keep today's price, keep the warning in the output.** For 187 and 199 equations the integral stayed too inexact and today's score was kept.
- **Nesting:** the price up to 4 bits did not remove a right nested answer here. But every answer is ranked among equations found WITHOUT the price; a search under it could find fewer nested ones. Over 560 open sets and these laws: nest = 4 won 2, lost 0.
- **Prior on g:** 9 : 9 over both.
- **What limits us here is the search, not the ranking:** of the 31 wrong answers the right form was among the 60 best scored equations in 6, in 25 it was not (never scored, or far down). No change of prices can repair those 25.
- Some wrong answers are nearly right ones, e.g. sqrt(x) for sqrt(x - .4), with errors of 1e-4: at 5% noise the data do not separate them.

# Why the search misses 25 forms (laws_trace.py, laws_oracle.py, laws_scan.py; nothing built)
Lead = score of the true form (constants started at the truth, best of several ways to write it) minus the best equation found, nats.

| law | true form | lead | today, s -> 5 times the limit, s | where it is lost |
|---|---|---|---|---|
| 850003 | cos((c + x1)) + mul(x1, x2) + x1 | -5.0 | 50 | DATA: the score prefers the shorter answer |
| 850015 | div(cos(ln((c + ln(x2)))), x1) + x1 | +5.4 | 111 -> 49 | function in function: cos(ln(c + ln x2)) / x1, no part above ln x2 + c ever fitted |
| 850028 | div(x1, (c + add(cos(x1), sqrt(x1)))) + x1 | -7.9 | 47 | DATA: the score prefers the shorter answer |
| 850048 | mul(add(cos(c*sqrt(x1)), x1), x1) + x1 | -19.1 | 35 | DATA: the score prefers the shorter answer |
| 850057 | mul(add(x1, x2), cos(exp(c*inv(x2)))) + x1 | +270.0 | 111 -> 550 | PHASE: cos(exp(c / x2)) |
| 850062 | sin(c*inv(sq(sub(ln(x1), x1)))) + x1 | -6.5 | 75 | DATA: the score prefers the shorter answer |
| 850067 | cos(div(sq(x1), sqrt((c + x1)))) + x1 | +11.2 | 111 -> 93 | block inside a block: cos(x1^2 / sqrt(c + x1)) |
| 850068 | div(mul(x1, x2), (c + add(div(x3, x4), x2))) + x1 | +47.1 | 111 -> 91 | two factors in front of a fraction with a three-part denominator |
| 850090 | mul(cos(mul((c + sub(x2, x3)), x1)), x2) + x1 | +658.8 | 3 -> 3 | PHASE: cos(x1 (x2 - x3 - 2.8)); search gives up after 3 s with y = x1 |
| 850125 | sin(sub(mul((c + sin(x1)), x1), x2)) + x1 | +52.0 | 111 -> 341 | PHASE, and missing block x1 sin x1 |
| 850129 | exp(sub(x2, mul((c + exp(x2)), x1))) + x1 | +31.1 | 110 -> 176 | missing block x1 exp(x2): found when it is handed over |
| 850140 | cos(c*div(mul(ln(x1), x2), x3)) + x1 | +514.3 | 111 -> 190 | PHASE, and missing block x2 ln(x1) / x3 |
| 850147 | sin(c*div(sin(x2), x1)) + x1 | -5.2 | 30 | DATA: the score prefers the shorter answer |
| 850156 | exp(sin(cos(c*x1))) + x1 | -3.4 | 60 | DATA: the score prefers the shorter answer |
| 850210 | cos(mul((c + neg(exp(c*x1))), x1)) + x1 | +17.0 | 111 -> 108 | missing block x1 exp(c x1): found when it is handed over |
| 850213 | sin(add(c*exp(c*x1), x1)) + x1 | -10.5 | 39 | DATA: the score prefers the shorter answer |
| 850228 | sin(c*inv(x1)) + x1 | -1.8 | 55 | DATA: the score prefers the shorter answer |
| 850253 | div(cos(x1), (c + exp(x1))) + x1 | +0.4 | 101 -> 49 | practically a tie |
| 850273 | div(mul(sq(x1), x2), (c + x1)) + x1 | -2.1 | 91 | DATA: the score prefers the shorter answer |
| 850283 | cos(div(mul((c + x2), x3), x1)) + x1 | +530.1 | 107 -> 103 | PHASE: cos(x3 (x2 - .4) / x1), missing block x2 x3 / x1 |
| 850285 | sqrt(add(div((c + x2), x1), x3)) + x1 | +0.6 | 111 -> 59 | practically a tie |
| 850320 | div(mul(x1, x2), (c + x1)) + mul(x1, x2) + x1 | -4.4 | 8 | DATA: the score prefers the shorter answer |
| 850325 | mul(mul((c + x2), sin((c + x2))), x1) + x1 | +2.7 | 111 -> 51 | product of two blocks with a constant: (c + x2) sin(c + x2) x1; small lead |
| 850349 | mul(sqrt(div((c + x4), x2)), x1) + x1 + x3 | -2.0 | 108 | DATA: the score prefers the shorter answer |
| 850353 | exp(sub(x1, sin(c*inv(x1)))) + x1 | -18.6 | 46 | DATA: the score prefers the shorter answer |

**1. By the data: 12 of 25.** Today's score prefers the reported equation by 1.8 to 19 nats (an upper limit: there may be a shorter way to write the truth). No search can help.
**2. By the search: 13.** In none of them was the true form fitted even once. **Not time:** with 5 times the limit 12 of 13 stopped by themselves and 13 of 13 still missed; 850140, 850057 and 850129 came nearer, none arrived. (First time: both noise models together; second: the better noise model alone.) Not a failed fit of a proposed form either, since none was proposed.
**3. Missing blocks: needed in 5, but adding them does not help.** Inside a function the search offers x, u(x), x_i x_j, x_i / x_j and a few more, but not u(x_i) x_j nor x_i x_j / x_k. Five laws need one of these. Handed exactly the right block, 2 of 5 are found (850129, 850210, there in a longer way of writing). With ALL such blocks on the list, what a real change could offer, over 10 laws: found 0, nearer to the true form's score in 2, farther in 4 (the longer list uses up the time), unchanged in 4.
**4. The phase under sin and cos, also 5 of 13; 3 laws are in both groups, and those 3 are not found even with the right block handed over. So I take the phase as the main cause; by count alone it is a tie. The five:** (850057, 850090, 850125, 850140, 850283), with the largest leads (52 to 659 nats). These functions have no inverse on the data, so the search enters only near a fit it already has; an argument that is wrong by more than about 1 radian gives no signal. It scans frequencies for plain inputs only (12 values up to 6 half turns over the range). The model's own 4 starts also fail when the true form is GIVEN, by 660 to 722 nats, for 850057, 850090, 850125, 850140 and 850210 (not for 850283).

**Would a scan have a signal?** Share of y - a - b x1 explained by b sin(c t) + b' cos(c t), c scanned up to 40 radians over the range of t, phase in closed form:
| law | best single true summand t of the argument | best pair | best single block of the list with the added blocks |
|---|---|---|---|
| 850140 | 1.00 | - | (without the added block .73) |
| 850283 | .93 | 1.00 | .93, the right one |
| 850210 (missing block) | .95 | 1.00 | .96, x1^3 |
| 850125 | .08 | .83 | .45, x1^2 x2 |
| 850090 (with x2 in front) | .06 | .29 | .14 |

So yes for 850140, 850283, 850210; perhaps for 850125; not for 850090. 850057 was not scanned with its own constant.

**One proposal, not built: a frequency scan inside sin and cos.** For every block t of the list, with u(x_i) x_j and x_i x_j / x_k added for this step only: scan c, phase and size in closed form, and give the best few b sin(c t + d) to the existing regression as starting points; it then adds the rest of the argument. Cost: not measured; 270 blocks x 600 frequencies per residual. It changes neither prior nor score.
Expected gain (a guess from the table; the scan there was given the residual after a + b x1, the right one for these laws): 2 or 3 of these 50 laws; nothing on laws without sin or cos. Risk: more ways to fit noise by a fast sine; the finer list costs time in runs that already use all of it.
Marks if it is built: on the 360 opened laws, or a part chosen by seed, right won - lost >= +3 and none lost by time; on the 112 family seeds right won - lost >= 0 and mean error at most .002 worse; time at most 5 s more in the median. A claim needs new laws.

**The other 6** (a right form was scored, not first): behind by 6.1, 6.8, 2.7, 7.9, .6 and 5.7 nats. In 5 the best way of writing the truth is also behind (by .3 to 13.9): data. In 850050 another way, cos(x2) / (x1 (c + x3)), would lead by 3.4 nats and was not scored.
**Not repeated from earlier attempts** (search_additive.md): removing the 3-nat gate, an always open context in peel, deeper grammars.

