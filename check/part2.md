# Part 2: blind.py against model.py
81 data sets (1, 2, 5 inputs; 20, 60, 200 rows; normal, lognormal, Poisson; three truths), 12,636 equations, both outputs. `compare.py`, `shares.py`, `refused.py`, `refcheck.py`; tables: `compare.txt`.

| | equations | result |
|---|---|---|
| Evidence, no constant, normal and lognormal | 4,968 | 4,966 equal within .01 nats, 2 refused by the program |
| Evidence, no constant, Poisson | 2,484 | 2,450 within .01; **32 refused by the program**, 1 lower by .11, 1 higher by 5.45 (my optimum was the worse one) |
| Evidence, one or two constants | 5,184 | 2,283 refused (1,826 are two ways to write one function; in 457 the constant ran to a limit); of the 2,901 others 1,922 within .01, **177 (6%) more than 1 nat below my optimum**, 223 above it |
| Prior from the page alone, no constant | 7,452 | 6,880 within .05 nats; the rest are pointers, whose price the page lacks (up to 2.8) |
| Prior from the page alone, with a constant | 5,184 | **0 within .05 nats** (up to 8.4): price of a constant not on the page |
| Prior with the prices of the code | 12,636 | 12,062 within 1e-9; the 574 others hold a repeated part: with the pointer rule of the code all 12,636 agree to 1e-9 |
| Shares, no constant, same prior | 81 sets | same best equation 81 of 81; total variation below .005 in all |
| Shares, all | 81 sets | same best 81 of 81; total variation median below 1e-5, largest .60; in 8 sets an equation with more than .01 of my probability is refused or stuck |
| Closed form of the evidence against its definition | 3 cases | equal to 7e-12, if the noise prior is d(s^2) / s^2 |
| reference.py: 6 kinds of constant, 4 exp outputs, my own integrals | 10 | equal to .0001 nats, one .006 |
| sampler.py: full matrix of my own on 111 equations | 1 | keeps the posterior to 6e-16; `law` equal to 3e-15 |

## Each difference
**Real mismatches, page against code**
1. **"No term, exp output" is still a second equation.** The page says "count first; leave out the second", and does not say that this was never done. The code scores both. Same evidence, prior 1/5 against 4/5. Effect on answers: part 3.
2. **Poisson (and lognormal) with linear output: 34 equations refused although a fit exists.** The optimizer steps to a negative mean, the residual is replaced by 1e3 sd, the equation gets probability 0. The page has no such rule; its table lists "refused" only for columns above 1e12 and for equal functions. All 34 have an exp truth, so no share of a best equation moved here.
3. **The exp output exists only if more than half of y is positive** (`infer.build`). A rule of the space that looks at y; not on the page (only in reference_cases.md).

4. **Added later (`false_refusal.py`): 211 of the 457 equations I had listed as "constant ran to a limit" have a regular optimum** by the program's own fit and rank rule, from another start. All 4 fixed starts end in a flat corner (c near 0), the rank rule fires, and the equation gets probability 0 instead of a slightly low value. Example: normal noise on ln y, y = a + b exp(c x): starts c = -.43, -.22, -.11, -.87, optimum near c = +.12. That is 211 of 5,184 equations with a constant (4%). None is within 3 nats of the best equation of its set, so no reported answer moves here.

**Approximations the page names:** missed optima with constants ("best of 4 starts": named, its size is not: 6% of these equations by more than 1 nat, and that is a lower limit, my optimum is not proven either); order of the roots ("within 1 nat"); equal functions refused.

**Page unclear:** `gaps.md`. Settled by the code: pointers go only to parts WITHOUT a constant, and parts with constants are not counted; dictionary also has sub, 1/x, eml, "1"; "1/sigma" (docstring) is d(s^2)/s^2, a constant of ln 2 that matters only between Poisson and the others; "one tree per class" holds for constant-free terms only, sin(x + c) and cos(x + c) both count.

**Own errors:** blind.py priced cos and cube as constants (`startswith("c")`); found here, repaired, table is after the repair. My words lacked eml, sub, 1/x (the page does not price them).

**Verdict of part 2:** for equations without constants and repeated parts, the program computes prior, evidence and posterior of the page to rounding error. With constants the page cannot be checked from its text, and the program's number is an optimizer's result.
