# Why do strongly correlated inputs hurt us?  Phase 1: theory, simulation, the 560 open sets
**Not done: the diagnosis on the 124 real sets.** The rules of this work forbid the real TEST half; that it is open now was only reported by another session, and the permission check refused to unpack it. The owner has to say so. Everything below uses simulated inputs or the 560 open sets.

**Hypothesis:** today's prior on the coefficients (G: b ~ N(0, N s^2 (Z'Z)^-1)) lets large opposite coefficients of correlated inputs go free; an independent prior (I: b_k ~ N(0, s^2 tau) on standardised columns) would charge them and close the gap.
**Result: the mechanism is real, but it does not explain the loss.** Changing the prior closes none of the gap in simulation. What is missing is the many small contributions.

## Theory
- Evidence of I, closed form: -1/2 log|1 + tau Z'Z| - (N-1)/2 log(y'(1 + tau ZZ')^-1 y / y'y). For uncorrelated columns tau = 1 is exactly today's prior. tau integrated over (1 + tau)^-1.5 / 2 is the hyper-g/n prior in other words. Cost K^3 per score, small; the fast rank-1 scores need Z'Z + 1/tau in place of Z'Z.
- G charges nothing for size: right. But I charges little: the size enters through a logarithm once tau is integrated. Two columns, y = their difference: at correlation .99 I takes 5 nats off, at .9999 (coefficients of 70) 9 nats, out of about 150. And I makes a nearly equal column cheaper to add (3.0 instead of 5.3 nats).
- For new rows of the same kind, large opposite coefficients of a GIVEN linear equation do not hurt: the expected extra error of least squares is about s^2 K / N, whatever the correlation. They do hurt when the new rows are unlike the old ones, or behind an exp output, where an error in the exponent is multiplied. That fits the reported NIR fold, which we have not checked.
- Lost with I: the score then depends on how a sum is split into terms. x1 (c + x2) and x1 x2 + c x1 are one function with one score today; under I not. The scale of a term is taken from the data (standard deviation of its column).

## Simulation (indep_prior.py; 130 rows, 200-235 plain inputs, 15 sets per line, noise .1 / .5; table: results/true_sampler/indep_prior.txt)
Error on 2,000 new rows / variance of the signal:
| inputs | today | same equation, coefficients under I | equation AND coefficients under I | averaged over equations (G) | **equation + background** | ridge | lasso |
|---|---|---|---|---|---|---|---|
| spectra, 3 substances | .388 / .459 | .388 / .460 | .418 / .478 | .382 / .445 | **.169 / .258** | .051 / .176 | .136 / .171 |
| spectra, 3 inputs | .003 / .021 | .003 / .021 | .003 / .021 | .003 / .020 | .001 / .017 | .001 / .018 | .001 / .017 |
| 200 small effects, correlation .5 | .758 / .677 | .757 / .675 | .757 / .674 | .712 / .618 | **.280 / .381** | .272 / .400 | .425 / .511 |
| 200 small effects, correlation .9 | .292 / .347 | .291 / .346 | .290 / .340 | .274 / .314 | **.123 / .209** | .115 / .212 | .182 / .257 |
| 5 effects, correlation 0 | .0006 / .035 | .0006 / .035 | .0006 / .035 | .0006 / .033 | .0016 / .036 | .363 / .619 | .002 / .057 |
| 5 effects, correlation .9 | .135 / .125 (*) | the same | .134 / .123 | .134 / .115 | .001 / .049 | .161 / .141 | .003 / .043 |

- Largest coefficient of today's equations: about 1 in every row. The huge coefficients did not even arise, because the prior on the NUMBER of terms keeps equations at 1 to 3 terms. Lasso uses 10 to 100.
- Lasso's own terms with least squares are worse than lasso: with many terms shrinkage does matter. With our few terms it does not.
- (*) My small stepwise search got stuck in 3 of 30 sets (64 to 227 nats below the truth). The package's search did not: on the 8 worst or first sets it reached at least the score of the truth each time.

## The 560 open sets: only the coefficients of our stored equations changed to I (507 linear equations)
Error in range: test1 .0932 -> .0927, breadth .1686 -> .1679, dense .3855 -> .3836. **Shrinkage alone closes less than 1% of the error.** Right terms do not change by construction. The chosen terms are little correlated there (smallest eigenvalue, median .5 to .7).

## Proposal, ONE change (nothing started)
**y = equation + background + noise.** Background: a small effect of EVERY input, u_j ~ N(0, s^2 t). It is the "many small effects" model we already compute, but together with the equation instead of against it. Proper prior, closed form: the noise covariance becomes 1 + t XX', so one multiplication of y and of every column brings back today's formula, prior and search. t from a short grid with its own prior; t = 0 is today's method. The equation keeps its meaning; the output adds one line ("background: x% of the variance").
Against it: on the real sets the present line of many small effects, used where it leads, gained only .008 (grid-audit notes); clean sparse sets lose a little (.0006 -> .0016 above); the search runs once per t, or t is set first; exp output and the noise model for ln y need their own treatment.
**Marks, before any run**, same time limit, paired against today's version:
| data | mark |
|---|---|
| 560 family sets | right terms won - lost >= 0; mean capped error in range at most .002 worse |
| real development sets (which ones: the owner's word) | mean capped error lower, 80% interval of the paired difference excludes 0; gap to lasso on sets with more than 50 inputs at least halved |
| equation with t > 0 on family sets that are truly sparse (normal noise) | at most 10% |
Passing on development data is no claim: that needs new sealed sets.

## Reported by another session on 117 open real sets, not checked here (branch synthesis, notes/real_loss.md)
On the inputs our equation already uses, shrinking the linear coefficients changes the error by .000 [-.001, +.002]; with more than 50 inputs by -.001 [-.007, +.001]. The loss on wide sets comes from inputs left out (+.076) and runaway predictions (+.053). All inputs with small independent coefficients close 91% of the gap to lasso there, the posterior average over linear equations 98%.
This agrees with the simulation: which and how many inputs enter matters, not the size of the chosen coefficients. It also sets the bar: "equation + background" must beat that average, which exists already, or offer something it does not (one readable equation). In the simulation above averaging over the equations met by my small stepwise search helped little; that is not the same average.

# Equation + background, built (background.py; `background=.5, g="hyper"` in the prior; off by default)
**Off = today:** 600 scores equal to 1e-13. **Evidence** equals a direct calculation from the definition (generalised least squares, background.py's own test) to 1e-8.
**Changed before the run:** the option needs the prior on g. With g = N it switched on in 44% of the sparse sets looked at (32 test1 sets with at most 10 true terms, none of them a seed of the run), with the prior on g in 12%. Reason: with g = N a fit better than 1 / N of the variance is hardly rewarded, so a background that shrinks the signal looks useful where there is none. So the run compares TWO changes together with today: background and prior on g.
**Run:** every fifth of the 560 open sets, 120 s, against the stored answers of today's version (rules_run.py, same settings and machine). Marks as proposed: right terms won - lost >= 0; mean capped error in range at most .002 worse; background on (its best t > 0) in at most 10% of the truly sparse sets, defined now: block test1 (normal noise), at most 10 true terms. No mark: dense sets against ridge, lasso and the average over linear equations.
**Excluded:** exp output and ln y noise compete only without a background.
**Added while the run was going, before any result was seen:** the prior on g alone on the same 112 sets, whatever the first run says, and 10 of today's fits again, because the stored ones were made under another load of the machine. The marks stay as they are, 10% included.
**First start stopped after 13 sets** (the search proposed an exp output for a model with a background; my assert ended it). Such equations now have no evidence; all 112 sets run again from the start, no result was looked at beyond t of the first sets.

## Second question, marks fixed before the run: add the background AFTER today's search
On the 112 sets I saw, after reading the marks above, that adding the background to today's unchanged equation keeps 91% of the gain. That was found on these sets, so it is checked on the other 448 open sets, from the stored equations, no new fits (background_after.py .. rest). The equation and so the right terms cannot change; t = its best value given the equation, prior on g.
Marks: mean capped error in range lower, 80% interval of the paired difference excludes 0; background on in at most 10% of the truly sparse sets (test1, at most 10 terms); no block (test1, breadth, dense) worse by more than .002. Beside it: today's line of many small effects INSTEAD of the equation where it leads.

# Results
**1. Background inside the search, 112 sets, against today: TWO OF THREE MARKS FAILED.**
| arm | right won : lost | mean error, today -> arm | difference (error) |
|---|---|---|---|
| background and prior on g | **6 : 9 (failed)** | .267 -> .193 (met) | -.075 (.017) |
| prior on g alone | 4 : 2 | .267 -> .270 | +.003 (.009) |
| today again, 10 sets | 0 : 0, no equation differs | same | 0 |

- Background on in 7 of 51 truly sparse sets = **14%, mark 10%: failed.**
- The loss is the background's, not the prior on g's: against that arm it is 4 : 9. The background swallows the equation: in 24 of the 41 sets where it is on no term is left; of 540 detectable true terms 447 are found, today 509. That is the opposite of one readable equation.
- Means, 20 dense sets: today .667, background .347, average over linear equations .409, ridge .380, lasso .432. Times are within the limit (median 16 s, largest 111 s).

**2. Background added AFTER today's search, the other 448 open sets, no new fits: ALL MARKS MET.** The equation is today's, so are the right terms.
| sets | n | background on | today | + background | difference (error) |
|---|---|---|---|---|---|
| all | 448 | 27% | .214 | .169 | -.045 (.006), 80% interval -.053 to -.038 |
| test1, at most 10 terms | 226 | **5%** (mark 10%) | .094 | .090 | -.005 (.002) |
| test1, more | 62 | 48% | .255 | .208 | -.047 (.012) |
| breadth | 80 | 20% | .229 | .206 | -.023 (.009) |
| dense | 80 | 82% | .508 | .326 | -.182 (.022) |

Better in 108 sets by more than .001, worse in 2 (at most .006). Outside the range: .352 -> .328.
**How much of this is new?** Little. Today's line of many small effects, used INSTEAD of the equation where it leads, already gives -.038. The background gives .0075 (.003) more, and it keeps equation and prediction together. That line brought only .008 on the real sets, so a large gain there is not to be expected.

**3. Simulated correlated inputs through the package (6 sets per line, error at noise .1 / .5):**
| inputs | today | background after | in the search | instead | ridge | lasso |
|---|---|---|---|---|---|---|
| spectra, 3 substances | .221 / .091 | .221 / .091 | .220 / .090 | .221 / .084 | .209 / .060 | .273 / .118 |
| spectra, 3 inputs | .0005 / .025 | .0004 / .015 | .0006 / .015 | .0009 / .016 | .0008 / .017 | .0006 / .016 |
| 200 small effects, correlation .9 | .519 / .287 | .230 / .210 | .206 / .177 | .247 / .177 | .203 / .174 | .302 / .231 |
| 5 effects, correlation .9 | .001 / .051 | .001 / .051 | .001 / .059 | .001 / .057 | .167 / .160 | .002 / .049 |

**Correction to phase 1:** on spectra of 3 substances the package is NOT behind lasso; the gap shown there came from my small stepwise search, which finds worse equations than the package. For many small effects the gap is real.

**Conclusion.** The background inside the search is rejected. Added after the search it is safe and useful on these data, but mostly a tidier form of what exists. All of this is development data.

**Background after the search on 101 open real development sets, reported by another session, not checked here** (synthesis d623f094, notes/real_after.md): .557 -> .547, difference -.009, 80% [-.014, -.006]; more than 50 inputs .647 -> .614, 36% of the gap to lasso closed: **my mark (half) FAILED**. It could act in 252 of 505 folds only (normal noise, linear output); one set worse by .019; none of the 11 runaway folds removed. About three quarters of the remaining wide gap lies in sets where it can act in at most one fold.
Open, not built: ln y noise WITH exp output is linear in ln y, so the same formula holds exactly there. Behind exp with normal noise, and ln y noise with linear output, it does not.
Counted there by the same session from stored rows, not checked: of the 253 folds where the background cannot act, 173 are ln y noise with linear output (42 of the 48 folds with more than 50 inputs), 40 ln y noise with exp output (2 wide), 40 normal noise with exp output (4 wide). So the exact extension would not reach the wide gap; not built.
