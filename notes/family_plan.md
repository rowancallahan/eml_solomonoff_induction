# Family test: sparse linear regression, some with a few mild terms
Defined 23 December, before any run, by the auditor, without opening our prior, search or proposals (known from the audit: our factor screen proposes "power times library function" and was tuned on laws with an added linear term; our version has a linear-only option).
The owner's order: mainly pure sparse linear, then linear plus a few interactions, low-degree polynomials, ratios and the like; nested formulas matter little. `audit/family.py`, sha256 077d807179da7463. Since 23 December, 08:00 UTC, sha256 1eaa588adf78919b: only the range of open seeds grew from 810,999 to 811,999; 151 old data sets are identical, bit for bit. Since 24 December, 01:01 UTC, sha256 33412b388eeb2c08: again only the range, to 812,199 (200 old sets identical); family_dense.py c8a6d2e6b6064957, to 840,199 (100 identical).

**Definition fixed on 23 December: according to the coordinating session the owner has seen the mix and agrees. TEST 1 is drawn only after a version is frozen and the owner says go.**

## Definition
1. Exact shares in every 20 seeds: **10 linear only (L), 9 linear + 1-3 mild terms (M), 1 with 1-3 mild terms and no linear one (N)**. In 360: 180 / 162 / 18. Reason: the owner's order; N only checks that a linear part is not taken for granted.
2. Linear terms: 1-8 (uniform); in 1/3 of L and 1/6 of M 10-40 instead, where lasso has beaten us.
3. Mild terms, never nested: interaction x_i x_j .35, square .15, cube .05, ratio x_i / x_j .15, log x .15, sin(w x) .075, cos(w x) .075 with w in 1-3. Reason: interactions and curvature are the usual extensions; sine is rare in such data.
4. Half of the inputs of mild terms also act linearly, the others are any input.
5. p log-uniform 5-1000 (at least twice the linear terms), N log-uniform 50-500 (at least four times), drawn independently: N < p in 161 of the first 360.
6. Inputs, per data set: half uniform on (.5, 5), half N(0, 1) (then no log, no ratio). Neighbouring columns correlated (AR 1): half 0, a quarter .5, a quarter .8.
7. Size of a term = sd of its contribution, log-uniform .1-1, random sign: a tenfold spread with small effects.
8. Intercept: none in 1/4, else uniform within 2 sd of the signal.
9. Noise sd = .1, .3 or 1 times the signal's sd (R2 .99, .92, .5), a third each.
10. No data set is rejected or redrawn for any reason.

Of the terms in seeds 810,000-810,359, 59% of the linear and 64% of the mild ones are detectable (below); in 158 data sets all are, in 30 none.

## Ten examples (development seeds)
```
810006 L p=402 N=183 rho=0.0 noise=0.1 N(0,1) seen 2/2: 0.6305*x85 + -0.3473*x132
810064 L p=656 N=79 rho=0.0 noise=0.1 U(.5,5) seen 3/3: -0.5071 + -0.3797*x51 + -0.6276*x480 + 0.4694*x527
810010 L p=31 N=363 rho=0.8 noise=0.3 N(0,1) seen 12/13: -0.217 + -0.9549*x23 + 0.8512*x30 + -0.1067*x2 + 0.8293*x4 + 0.6781*x20 + -0.3365*x22 + 0.3646*x15 + -0.5914*x5 + 0.3771*x11 + 0.5043*x18 + 0.4126*x31 + -0.4862*x29 + 0.6082*x1
810068 L p=14 N=75 rho=0.0 noise=0.1 N(0,1) seen 6/6: 1.559 + 0.6093*x7 + 0.1903*x6 + 0.4891*x10 + -0.8887*x1 + 0.478*x9 + 0.2376*x14
810077 M p=45 N=193 rho=0.8 noise=1.0 U(.5,5) seen 0/6: -0.6639 + -0.4644*x26 + 0.4357*x41 + 0.1842*x18 + -0.02172*x26*x30 + -0.08404*x12*x41 + 0.1438*x26*x41
810063 M p=818 N=441 rho=0.0 noise=0.1 U(.5,5) seen 3/3: -0.7004 + -0.2003*x96 + -0.2203*x621/x96 + 0.07321*x96*x172
810051 M p=311 N=97 rho=0.5 noise=1.0 U(.5,5) seen 1/8: 0.1485 + -0.1363*x235 + 0.1549*x209 + 0.2693*x3 + -0.1197*x200 + -0.1262*x304 + 0.5016*x133 + 0.7307*cos(1.15*x209) + 1.079*log(x235)
810085 M p=23 N=78 rho=0.8 noise=0.3 N(0,1) seen 3/4: 1.641 + -0.1039*x22 + -0.2969*x14 + -0.7607*x11 + -0.2285*cos(1.82*x22)
810073 M p=205 N=361 rho=0.0 noise=0.3 N(0,1) seen 7/7: 0.1075*x127 + 0.8652*x41 + -0.1107*x39 + -0.2548*x108 + 0.1472*x114 + -0.227*x39*x152 + -0.1136*x114**3
810059 N p=613 N=146 rho=0.0 noise=0.3 U(.5,5) seen 1/1: 0.3016*x246/x525
```

## DECIDED BY THE OWNER, 23 December, before any freeze: two main goals of equal rank
Asked which goal the main family test should measure, the owner answered "Both, reported equally". This replaces every older sentence here that names squared error in range as the only main number, for TEST 1 and for the breadth block.
1. **Right terms** (equation picks): number of data sets with every detectable term and no false one.
2. **Squared error in range** (mse_in; equation and prediction picks).
- **No verdict by p value.** The owner, the same day: "We want the posterior of how much it's improving, not just the p-value"; the 95% credible interval, "or even like an 80%", should be "improving more than a certain amount". This replaces every p threshold in this file, the ".05 / n" of the running count included. Script: `audit/posterior.py`.
- **Posterior of the improvement**, paired over data sets. Squared error: Bayesian bootstrap. Right answers: Dirichlet(1/2, 1/2, 1/2) on only ours / only the rival / no difference. Reported for every rival: median improvement, 95% and 80% interval, probability that it exceeds the amount.
- **Minimum amounts.** Right answers: 3 points of 100. Squared error, set by the owner on 23 December through the coordinating session: an improvement counts from **.01 or 10% of our gap to the leader, whichever is bigger** (their examples: leader 1, ours 2: .1; leader 0, ours .1: .01). Gap = our mean error minus the lowest mean error of any arm on the same data sets, both from the BASE version, fixed before the variant is run; .01 where we lead (`posterior.gap_amount`). This is the amount for changes of our own method; against a rival itself it is .01.
- **Verdict:** "ahead by the amount" = the whole interval lies above the amount; "ahead, amount open" = above 0 only; "BEHIND" = below 0; "equal" = within +- the amount; else "open". **95% interval in sealed tests, 80% when choosing among our own variants on development data.**
- Each goal has its own verdict against each rival, side by side in the same table and sentence, also when only one is good. "Ahead" of a package needs all its picks. "Best at naming the terms" or "best at predicting" needs "ahead by the amount" against every rival of the group at that goal.
- **What a posterior does not repair:** whoever tries many variants and reports the best one still gets too high a number. So the sealed blocks, one use each, and the running count stay; every result names the number of tests so far.
- Limit, from the script's own check: for very skewed differences (most sets equal, few large) the 95% interval held the truth in 91% of repeated draws of 100 sets, otherwise 94-95%.
- Right terms against packages that only see x is by construction easy on M and N. So that comparison is shown by L, M and N, and the sentence about hidden terms uses the packages with the library.

## Scaling, the same everywhere
Every squared error in every table is a ratio per data set, squared error of the method / squared error of a constant **at the same points**, and the constant is the same for every method. So units and origin of y do not matter (`audit/scale_check.py`: y -> 1000 y + 77 changes nothing), and no data set weighs more in a mean because its y is large.

| table | target | constant in the denominator |
|---|---|---|
| family, breadth and dense blocks, new laws | noiseless truth at 2,000 fresh points | mean of the truth at these points, i.e. its variance |
| new real sets, 5 folds | held-out y | mean of the training rows |
| older 28 real sets | held-out y | was the training median; to be changed to the training mean, then like the line above |
| the 12 suites of the old grid | noiseless truth (SRBench: held-out points) | training median; closed tables, left as they are |

- Cap: 1 per data set (the constant itself); failed, late or not finite = 1. The uncapped median and the number of sets worse than the constant stand beside it on real data.
- What still weighs unevenly: hard data sets. A set where everybody has .5 can move a mean more than one where everybody has .002. That is wanted (it counts variance that is explained), but it hides gains on easy sets; those show in the right answers.
- Intervals assume no normal errors: they come from reweighting the observed differences between data sets (Bayesian bootstrap), so skewed differences stay skewed.

## Grades
- **First of the two main numbers, in this list: relative squared error in range against the noiseless law, capped at 1** (2,000 fresh inputs of the same distribution). Second: extrapolation (uniform inputs on 5-7.5; normal inputs 1.5 times as wide), absolute error.
- **A term is detectable** if its t value in the least-squares fit of the TRUE terms exceeds sqrt(2 ln M) + 2; M = p for one input, p(p - 1)/2 for two. Reason: sqrt(2 ln M) is what the best of M useless candidates reaches by chance; + 2 gives about 97% power to somebody who knows the form. It uses only the design and the noise, no method.
- **Right terms** (the other main number): every detectable term is there and no false one; a true but undetectable term may be there or not. For equations: after refitting the constants, the function is a combination of an intercept and true terms, all detectable ones with a coefficient other than 0.
- **Right variables** (beside it, the only count for purely linear packages on M and N): all inputs of the detectable terms, no input outside the true terms.
- **Strict**: exactly the true terms, every coefficient within 10%. Expected to be low for everybody.
- Also reported: detectable terms found, false terms per data set, each by L / M / N, by N < p, and by more than 8 linear terms. With nothing detectable, "right" means: no false term.
- Inner constants may be refitted only within limits, the same for every method: multipliers by a quarter, exponents by .05, a phase by .5, any other offset by .1. Without limits exp(.3 x) shrinks into a linear term and passes (found by the script's own test).
- With nothing detectable the training mean counts as right; it is printed as a reference line, so that this share is visible.
- Script: `audit/family_grade.py`; its test checks 60 data sets with the true law, moved constants, detectable terms only, a missing term, a false input and a false form.
- Comparison: posterior of the improvement, see the decision above. PySR and Operon count with both picks.

### Secondary measures of TEST 1, declared on 23 December before any freeze (the owner's main case, passed on by the coordinating session)
Equation picks only; posterior of the improvement with its 95% interval. Computed by `family_grade.py` with --ours.
- **(a) Hidden mild terms.** Sets with at least 2 linear terms and at least one detectable mild term (25 of the 100 development sets). Measure: share of the detectable mild terms found, mean over sets. *Found* = the equation, multiplied out, has a summand that is this term after refitting its inner constants within the limits above: right inputs, right form, any coefficient. An equivalent form counts; a stand-in of another form (x^2 for log x) does not.
- **(b) False symbolic terms on purely linear sets.** Measure: number per set of false summands that are not simply a constant times one input. Beside it: the number of sets with at least one.
- **How (a) is read:** never alone, because a long equation finds many terms by chance: lasso on the library finds 70% on the development sets, with 72 false symbolic terms per set. So the false symbolic terms on the same sets stand beside it, and "finds more hidden terms" needs a 95% interval of the difference above 0 and not more false symbolic terms. A level share with fewer false ones is reported as just that. Packages on x alone find none by construction; a lead over them in (a) is no achievement and is not reported as one.
- **(c) Close to the linear packages when all is linear.** L sets: difference in mse_in, ours minus each linear package on x, both picks. "Close" = the upper end of the 95% credible interval is below +.02. The margin is the auditor's choice.
- All three are secondary: they describe, and carry no claim of "best" whatever they show. The main numbers are the two decided by the owner.

## Rivals
- PySR and Operon (default and fair pick each). **Size limit:** 10-40 terms do not fit into 30 nodes, which is our setting, not their nature. Both also run with one larger limit (100-150, the same for all data sets, never chosen from the truth) on development sets; the setting with the lower mean mse_in over all of them goes into the test and is entered here beforehand.
- **Lasso with a term library** (one-SE and minimum rule, least squares on the selected terms), **susieR and spike-and-slab on the same library**. Library, the same for the three: all x; x^2, x^3, and log x where x > 0, for all inputs; products and ratios among the 30 inputs that a lasso on x alone and marginal correlation rank first; sin and cos with w = .5, 1, .. 4. The same three on x alone.
- **Two picks for each linear package too**, as for PySR and Operon: the prediction pick is the package's own fitted model (lasso with its own coefficients at the minimum; the full posterior mean of susieR and spike-and-slab), graded on error only; the equation pick is least squares on the selected terms. "Ahead" in error must hold against both. Reason, measured on development seeds before any rival run: lasso at the minimum has 0.180 with its own coefficients and 0.231 after least squares (x alone, 60 sets, N < p 0.281 v 0.394); susieR 0.235 v 0.302 (library, the first 24 sets to finish, mostly small ones).
- susieR's equation pick takes the best term of each 95% credible set (0.290 v 0.302 for inclusion > .5: x, x^2 and x^3 share their inclusion). L = 10 and L = 50, spike-and-slab with an expected size of 1 and of 5: the better in mean mse_in on development sets goes into the test, for the reason given for the size limit.
- Spike-and-slab on the library: the 1,000 columns with the largest |corr(column, y)| only. It needs about 108 s at 4,000 columns; the library has up to 19,635.
- **Library approved on 23 December** (grid-linear bab537c, after a second review of code and of the first ten development sets: 220 rows, all ok). One addition: susieR on the library gets a third pick, ending in _lin: in each credible set the linear term if the set contains one, else the most probable term. Reason: x and sin(.5 x) are nearly the same column, and the package then picks between them by chance.
  Measured on 30 development sets (810,000-810,029), library with w = 1 to 3 and this preference, against the library as it is: right terms susieR 10 v 5, spike-and-slab 5 v 4, lasso 1 v 1; mean mse_in of the equation susieR .324 v .300, spike-and-slab .277 v .251, of the prediction picks .256 v .234 and .202 v .202. More right terms, but no lower error: so the frequencies stay (.5, 1, .. 4) and the preference is a pick of its own.
- Every linear package is a rival twice, on x and on the library, each with all its picks. On x they are strong where the truth is linear, on the library where it is not; nobody told them which case they face, and neither is our method told.
- Limit: all columns have the same prior weight in susieR and spike-and-slab, their usual setting. With thousands of nonlinear columns that costs them linear terms. A lead over them on the library is a lead over that standard use, not over the best possible use.
- Side group, p <= 50 only: BMS and SISSO++. In the grid BMS had 0 of 40 on linear laws and needs more than 13.8 GB at p = 1000.
- TabPFN: reference for prediction without an equation, on development sets only, outside the ranking; rows over the time limit are kept and marked. Not planned for the sealed test (its inputs for prediction would be several GB).
- Reference lines, not rivals: least squares on the true terms (the floor), the training mean.
- 120 reference seconds, 8 GB, one thread, the same rules as in the new-law test. The term library is built by the grid-linear session and reviewed by the auditor before use. The packages' settings are frozen with a hash before each test block.

## Linear packages on development sets 810,000-810,099, and their settings for the test
grid-linear cdff84e, 2,400 rows, 6 not ok (susieR with L = 50 on the library, two sets, time). Full table: `audit/family_dev_linear.txt`; reference lines: `audit/family_floor.py`. CORRECTED 05:56 UTC: this said that no row of our method existed yet. Wrong: rows of our method and most of PySR and Operon on the same 100 sets were already on mild-symbolic and the host branches. The auditor had not looked for them and had seen none when the settings below were fixed; they follow the rule on mean mse_in alone.

| 100 sets | right terms | mse_in, equation | mse_in, prediction pick |
|---|---|---|---|
| spike-and-slab, x, size 5 | 53 | .230 | .205 |
| spike-and-slab, library, size 5 | 28 | .239 | **.171** |
| susieR, x, L = 50 | 48 | .295 | .230 |
| susieR, library, L = 10 | 28, _lin 43 | .259, _lin .258 | .210 |
| lasso, x | 3 (min), 20 (one-SE) | .243, .204 | .191 |
| lasso, library | 0, 7 | .275, .212 | .198 |
| *least squares on all true terms* | | | *.029* |
| *least squares on the detectable true terms* | *100* | *.198* | |

**Settings for the test, by the rule above (lower mean mse_in, here the mean of the equation and the prediction pick, because the rule did not say which):** spike-and-slab size 5 on both; susieR L = 50 on x (.262 v .263 for L = 10, practically equal), L = 10 on the library (.235 v .250, time-outs included); lasso keeps both rules. Committed as grid-linear 75c5dde (14 arms). Plain susieR on the library is dropped: _lin is at least as good in both numbers (right 43 v 28, error .258 v .259), so leaving it out does not help us.
Host speed drifted by 47% during this run, over the 20% limit. It matters only for time-outs; the three fits concerned were repeated. In a test block such a shard is repeated as a whole.

**What the reference lines mean.** An equation with exactly the detectable terms, the best "right terms" can ask for, has error .198: no better than lasso's own fit and worse than that of spike-and-slab. Shrunken fits also use the many small effects nobody can name. So:
- the right terms and a low error are two goals here, and a sparse equation can win the first and lose the second;
- both are reported; "best" without saying at what is not a permitted sentence;
- the rule stays that a lead in error must hold against the prediction picks as well. In return **our method may enter a prediction pick too** (for example its average over models), declared and frozen before the test, under the same name rule (_own), graded on error only.

## All rivals on development sets 810,000-810,099 (checked 23 December, 08:20 UTC)
Rows and table by mild-symbolic (7da3032c, results/mild_table_final.txt). The auditor graded all 33 arms again (`audit/family_dev_all.txt`): the same numbers everywhere. The 800 picks of PySR and Operon were made again from the raw fronts: identical. No failed row, none over 125 s, no counted shard over 20% drift.
**Known data, a331ec8 was developed with some of them in view: a description, no test.** Improvement of ours with 95% interval:

| rival | right terms (ours 68) | points | squared error (ours .182) | improvement |
|---|---|---|---|---|
| Operon, declared pick | 36 | +31 [+22, +41] | .187 | +.005 [-.037, +.048] open |
| PySR, default / length pick | 18 / 33 | +49 / +34 [+25, +44] | .272 / .261 | +.089 / +.078 [+.035, +.134] |
| PySR, size 120, length pick | 26 | +41 [+31, +52] | .223 | +.041 [+.007, +.080] |
| spike-and-slab on x, equation | 53 | +15 [+6, +24] | .230 | +.047 [+.007, +.097] |
| spike-and-slab, library, own fit | - | - | .171 | -.010 [-.045, +.022] open |

- Naming the terms: ahead of every arm by more than the amount. Predicting: level with the best, ahead of none of the best five arms.
- Hidden mild terms (a), 25 sets: ours 26 of 41 with .24 false symbolic terms per set, Operon 14 with 1.04, PySR's length pick 12 with 1.28, spike-and-slab on the library 26 with 3.40.
- Purely linear sets: BEHIND spike-and-slab and lasso on x in error, by .03 to .06. Mild sets: BEHIND spike-and-slab's own fit on the library by .042 [.008, .102].
- Our run on 810,043 exists twice with different equations (cut by the clock); the one of the complete run on one host counts, for all sets alike. With the other one: 67 right, the same error.

**Size limits for the test.** Operon: 30; it is better than 120 in both goals (.187 v .318; 36 v 16 right). PySR: the two limits split: 30 names more terms (33 v 26), 120 has the lower error with the length pick (.223 v .261). Both goals count equally, so **PySR runs with both limits and all four arms count**; "ahead of PySR" needs all of them. The earlier rule (one setting, lower mean error) was written when error was the only main number.

## Choices that could favour somebody
- **Us:** additive laws of unnested terms are the form of our model; the inputs of mild terms often act linearly too; the owner's list of terms is known to our developers. The detectable grade forgives missed small effects, which helps any method with a strong size penalty, ours included.
- **Library methods:** every mild term except the exact w of sin / cos is in their library; the 30-input rule can lose an interaction whose inputs have no linear effect.
- **PySR, Operon:** at a disadvantage with 10-40 terms (even with the larger limit) and hundreds of inputs. A lead there says little about symbolic search; that is why L, M and N are always shown separately.
- **Linear packages:** half of the data sets are exactly their model.
- Avoided this time: the linear term is not tied to x1; it is not of the same size as the law; no data set is dropped for being too easy or too hard; the kind of inputs does not tell whether there are mild terms, except that log and ratio need positive inputs.

## Seeds
| block | seeds | use |
|---|---|---|
| family, development | 810,000-810,999 | open to everybody: `family.draw(seed)` |
| family, development, second thousand | 811,000-811,999 | open since 23 December, 08:00 UTC; 811,000-811,499 reserved for the test of a combined search candidate (mild-symbolic) |
| family, fresh block for the printed shares | 812,000-812,199 | open since 24 December, reserved: notes/shares_block.md; with it 840,100-840,199 of family_dense.py |
| family, TEST 1 | 820,000-820,359 | sealed |
| semi-synthetic, confirmation of the near-tie note | 841,000-841,623 | one run, normal arm, 148 laws; rule fixed before at synthesis 4dfa5f7 (near.py f56e1224a93978b4) |
| semi-synthetic, development | 842,000-842,623 | open: `SEMI_BASE=842000` (semi_real.py on real-data); 156 laws x 4 noise arms |
| semi-synthetic, sealed | 847,000-847,623 | reserved, use not planned yet |
| lognormal noise, development | 843,000-843,199 | open, for real-data's check of what fitting normal noise only costs; no sealed partner |
| inner seeds of the lognormal block (family.draw inside family_logn.py) | 844,000-844,499 | reserved for it |
| random laws, development | 870,000-870,799 | open: `audit/new_laws_blocks.py dev` |
| random laws, closed until graded: test of the time patch | 870,800-871,066 (140 with 3-4 inputs, 60 with 1-2) | `audit/time_draw.py`; X, y in `data_new_laws/time200.npz`; 1,800 rows, first 300 as the small version |
| random laws, reserved: test of the random trees | 871,200-871,499 | not drawn |
| random laws, TEST 1 | 880,000-880,359 | sealed; side test, target: close to PySR and Operon in error |

Checked on every readable branch: no stored row and no script uses 800,000-849,999 or 870,000-899,999. The proposal was 1,000,000 and above; the audit's standing rule is no seed from 900,000 up, because the sealed holdouts are there and cannot be checked for a collision.
The code refuses test seeds without `FROZEN=<hash>`. That is a lock against accidents, not against intent: nobody but the auditor draws them, and only after a hash is entered below.

## Who sees what in a sealed test
- After the freeze and the owner's word the auditor draws the block and hands out X and y only (`audit/family_block.py export`, 20 data sets per file, sha256 of every file committed). Nobody else draws test seeds, and no driver computes an error: it would need the truth.
- Every driver, ours included, returns the equation as text; a prediction pick returns the whole fitted model as coefficients (or, for ours, as one equation). The auditor computes all errors.
- Before the freeze every driver runs on exported files of development sets and must reproduce its earlier rows. Checked for the exchange itself: lasso on the library, 6 sets, the same errors as computed by the driver.

Driver of PySR, Operon and ours, agreed with its session on 23 December before the dry run: a shard is 5 data sets (every 4th of a file), 92 shards with the breadth block; one assignment file on synthesis, read before every shard, and only the run of the host named there counts; the host factor before and after may differ by 20%, otherwise the shard is repeated. Rows carry the package's own training error, no other. The picks from the fronts are made by the auditor, from X, y and the fronts, with a script the auditor reviews before the freeze.
**Pass mark of the dry run (dev_00, 20 sets), fixed before it:** X and y bit for bit those of the stored rows; our equation identical wherever the search stopped by itself; no failed fit that had not failed before; for PySR and for Operon the median ratio of the training errors, new to stored, between .95 and 1.05. Outside it the cause is found before the freeze; the mark is not moved. Both packages are cut by the clock, so single sets may differ; every ratio beyond 1.5 either way is listed.

**Linear packages: driver READY TO FREEZE, grid-linear c38c6bc22d7d8bc49e54159337baac11e1b1ba4f.** It reads X and y only. Its session reproduced dev_00 (20 sets: 160 equations identical, 120 prediction picks to 7e-15); the auditor repeated that on 810,040-810,043 on another host: 32 of 32 equations identical, 24 prediction picks to 1e-15.
Shard frame around it: family_lin.py, lin_env.sh, lin_env.lock at grid-linear bcefe73 (family_lib.py byte-identical there); read by the auditor: it picks the sets, measures the host factor, repeats a drifted shard and merges the model files, one per shard. To be frozen with the driver.

## Dense block: truths that are not sparse
Asked for by the owner through the coordinating session on 23 December ("a general mix across sparse, not sparse, equations, wide, not wide"). Defined before anyone ran on it: `audit/family_dense.py`, sha256 db1db388a78d4df4. The 50 / 45 / 5 mix of TEST 1 is unchanged.
- **Development 840,000-840,099 (open), TEST 845,000-845,099 (sealed).** Unused before: no stored row on a readable branch has a seed in either range.
- Exact shares in every 10 seeds: **4 D dense only; 3 X dense + 1-5 large linear terms; 3 S the same + 1-2 mild symbolic terms** (kinds and shares of the family).
- Dense part: all inputs carry a small effect (half of the sets), or a random 50-100% of them; coefficients normal, one scale. In X and S it makes 20-60% of the signal's variance.
- Large terms: contribution sd log-uniform .3-1 before scaling, random sign.
- Inputs, correlation, N (50-500) and noise as in the family. p log-uniform **20**-1000, not 5-1000: a law with five small effects is an ordinary sparse law. N < p in 49 of the 100 development sets.
- No data set is rejected or redrawn.

**Grade.** "Right terms" is not used: nobody can name hundreds of tiny effects.
- **Main number: squared error in range**, against ridge and lasso first (`family_floor.py` gives ridge, penalty by 5-fold cross-validation; run by the auditor from X and y, no choice in it). Verdict by the 95% interval as everywhere.
- Large terms found (X, S): share of the detectable ones; a large term is detectable if its t value exceeds the family's limit with the dense part counted as noise.
- False symbolic terms per set. A linear term in an input that carries an effect is never false.
- **No false claim of a short law (D):** number of sets where an equation uses fewer than a tenth of the carrying inputs and its error exceeds ridge's by more than .05. An intercept-only answer counts there too: with N < p it is honest about naming nothing, but it predicts worse than ridge does.
- Reference lines, 100 development sets, mean squared error: ridge .412 (D .383, X .356, S .506); the best predictor for somebody who knows form and variances .239; least squares on the detectable large terms .767; training mean 1.
- **What to expect:** an equation of detectable terms alone loses here clearly. Without a dense hypothesis, ours will be behind ridge on D; that is the point of the block.
- Read once with TEST 1, same frozen version and settings, reported on its own line, never pooled.

**Dry run on dev_00, 23 December: MARK MET, checked by the auditor from the rows** (synthesis, results/family_sym_dev_00_*, family_lin_dev_00_*; drift at most 19%). X and y bit for bit; ours 20 of 20 equations identical; no failed fit, none over 125 s. Training error new / stored, median and range: Operon 1.000 (.997-1.000), PySR 1.000 (.951-1.000), Operon 120 1.000 (.990-1.001), PySR 120 1.000 (.604-1.517). Beyond 1.5: 810,007 and 810,019, both PySR 120, one better and one worse than before. Linear packages: 160 of 160 equations identical, 120 own models to 7e-15. All 120 picks from the fronts give the error their front states (`audit/pick_check.py`).
- family_arms.py (synthesis b3296d1) reviewed: reads the exported files only, checks their hashes, stops on doubled rows and missing fronts. The grading stops if an arm lacks a data set of a sealed block.
- Not covered: a fit of ours cut by the clock (none occurred); inputs of the kinds in the breadth block for PySR, Operon and ours. The auditor runs the frozen drivers on a few of the debug sets before the draw and looks only at whether they finish, as already done for the linear packages.

**Freeze list, provisional (23 December, 08:54 UTC; hashes checked by the auditor).** synthesis: family_drive.py 6a5d6dc c61aa65fc226ed8d; family_arms.py 18589aa 55775862330f6013; family_shard.sh 313ea1d 2fcdc436479a227e; new_law_env at ab1ff29: setup.sh f03b6186d8ddaccd, requirements.txt 7790ff9c1bb6ebed, julia_Manifest.toml 9389ee2154e93a8e. grid-linear bcefe73: family_lib.py 5f4b90d3dd93c4db, family_lin.py 201dda44f3832aed, lin_env.sh 60816bf2dce33260, lin_env.lock f37632dfa1b57899. Ours a331ec8 until another version is named; then family_drive.py changes with it and dev_00 is run again for ours.
Tags of the exported files: `test1` (820,000-820,359, 18 files), `breadth` (830,000-830,099, 5 files), `dense` (845,000-845,099, 5 files): 28 files, 112 shards of 5 sets. The first version of the assignment file (notes/family_shards.tsv on synthesis) and the rule for moving shards are frozen, not its later versions.

**Trial of the frozen drivers on 10 debug sets of the breadth block (839,000-839,009), 23 December:** ours (a331ec8), Operon, PySR 30 and 120: 40 of 40 fits finished in time, at most 1.5 GB; every reported equation and pick can be read, gives the package's own training error, and passes through the grading script. Only status, time, memory and these yes / no checks were looked at, no equation and no error; the rows are deleted. If another version of ours is frozen, this is repeated for it.

## Breadth block: outside the training recipe
100 data sets, **seeds 830,000-830,099, sealed**, asked for by the owner through the coordinating session. Same goal (sparse linear, some with mild terms), but with inputs, noise, mild terms and effect sizes the development generator does not have. It answers one question: does a result hold only inside our recipe?
- The definition was written on 23 December, before any method had run on the family's TEST. It is committed **encrypted**: `audit/family_b.py.enc`, sha256 of the plain text fb6c8e8738110e2aa5d7af5a2e8e8c06f4be0f0512f64414e919e56557376a78. Only the auditor and the owner can open it. Nobody working on the method is told more than the coordinator's message says, and there is no development twin. It is published with the result.
- Known in advance: the shares of L, M and N, the ranges of p and N and the number of terms are those of the family, and a data set may have none or several of the changes. The auditor tested the generator on seeds 839,000-839,099 (true laws; and on 839,000-839,009 the frozen driver of the linear packages, only to see whether it finishes: 140 of 140 fits ok, no error or equation was looked at); these count for nothing.
- Run once, with the same frozen version, rivals and settings as family TEST 1, graded by the same rules (`FAMILY=family_b family_grade.py`), reported separately as "outside the training recipe", never pooled with TEST 1.
- **How it is read, fixed now:** both main numbers against each rival, all picks, verdicts by the 95% interval as above. A lead of TEST 1, at either goal, that is not "ahead" here is reported as "inside our recipe only"; if we are behind here, that is said in the same sentence as the lead. A lead here without one in TEST 1 is no claim. With 100 data sets only medium or large differences can be shown.

## Rule for tests, and the running count
- One block, one frozen version, one grading. Then the block is development data, and the next test takes 360 new seeds (family: 820,360 onwards; random laws: 880,360 onwards), entered here before the draw.
- **Result of tests 2 to 4: notes/family_result.md.**
- **Every test is entered here before it is drawn and reported whatever comes out.** Any claim names the count: "test k of n since 22 December". The verdict is the one by credible interval above.

| no. | date | generator | seeds | frozen version | main result |
|---|---|---|---|---|---|
| 1 | 22-23 Dec | random laws + linear term | 850,000-850,359 | a331ec8e | BEHIND PySR and Operon, ahead of BMS and SISSO++ |
| 2 | entered 25 Dec, before the draw | family TEST 1 (main test) | 820,000-820,359 | final-v3, 9990795c | right terms: AHEAD of all; error: ahead of all, of spike-and-slab by a small amount |
| 3 | entered 25 Dec, before the draw | breadth block, read with no. 2 | 830,000-830,099 | final-v3, 9990795c | ahead of PySR and Operon at both goals; OPEN against spike-and-slab at both, against lasso and susieR in error |
| 4 | entered 25 Dec, before the draw | dense block, read with no. 2 | 845,000-845,099 | final-v3, 9990795c | right terms: ahead of all; error: ahead of PySR and Operon, BEHIND ridge, lasso, susieR |
| 5 | entered 26 Dec, before export and fits | real data, TEST half, 21 sets, one use (notes/real_test_plan.md) | - | final-v3-fix, 9db21775 | graded 26 Dec: ahead of no package; BEHIND lasso, spike-and-slab, susieR on x and TabPFN; Operon and PySR open (notes/real_test_result.md) |

Prepared, not run (they count from the day a version is entered above; the order may differ):

| test | data | sealed since | plan |
|---|---|---|---|
| random laws TEST 1, side test | 880,000-880,359 | 23 Dec | this file |

## Lognormal development block 843,000-843,199 (23 December, before any draw)
No open block has multiplicative noise: family.py, family_dense.py and new_laws.py all add normal noise. real-data writes a generator on top of family.py; the auditor reads it before the first counted fit. Conditions:
- y = f(x) exp(s e), e normal, f > 0. Half A: f = the family's law, constant chosen so that f stays positive on training and test inputs. Half B: f multiplicative (power law, exp of a linear sum, product), 1 to 4 inputs that matter. s from .05, .1, .2, .4, the same for both arms.
- **f is the MEDIAN of y; its mean is f exp(s^2/2)** (.1% to 8.3% higher). A normal fit aims at the mean, a lognormal one at the median. Errors are therefore given against both targets, each arm with the prediction as printed; "right" does not depend on that factor.
- Arms: normal noise only against the present choice by evidence, same sets, same time. Unit = data set. Halves A and B and the four s shown apart.
- "Detectable" is computed for the true model: weighted by 1/f in half A, on the log scale in half B.
- The other side belongs in the same table: sets with y > 0 and truly normal noise (from 810,000-811,999, by meta and y only), where the choice can only cost.
- A limit for harm is written down before the first counted fit. Sets drawn here are a stress case: their share in real data is not known from them.

**Generator read (real-data ea6a220d, 23 December, before any counted fit): two changes required.**
1. Inner seeds were 10^9 + i. Nobody uses seeds from 900,000 up (sealed holdouts, collisions cannot be checked): now 844,000 + (seed - 843,000) // 2.
2. The mark on squared error against the mean compared the lognormal answer AS PRINTED, which is a median. The true median itself has an error of .047 against the mean, averaged over the 200 sets (.0001, .0004, .017, .164 at s = .05, .1, .2, .4), five times the limit for harm: the target would decide. So the lognormal answer is multiplied by exp(v / 2), v = its own residual variance of log y on the training data, before it is compared with the mean. The auditor's condition "as printed" was wrong for this mark; as printed stays in the table beside it.
Right terms are also shown for the sets with at least one detectable term (164 of the 200 in the first draw).

Both changes checked in the code (real-data 3224a90, 23 December): inner seeds 844,000 and up, mark on the corrected answer. ACCEPTED before the first counted fit; 438 of 1,198 terms detectable in the new draw.

## Rule for choices among our own versions (owner, 23 December, 16:50 UTC)
Rule B is in force: 80% interval of the improvement above 0 AND best estimate at least the minimum amount. Not backwards. Sealed tests against rivals keep the strict rule with 95%. Entered in notes/sine_test.md. 811,500-811,699 are used there for the harm check of the sine candidate.

**RESULT of the lognormal block, recounted from the raw rows (real-data ab3babb; `audit/logn_check.py`, own code for errors and correction: every grade equal, errors to 3e-16). Both marks of harm MET: fitting normal noise only costs 26 points of right terms (80% 22 to 31; .745 -> .480) and .053 in squared error (.041 to .068).**
- The harm comes mainly from multiplicative laws (half B: 79 -> 31 of 100 right). In the family's own additive laws it is small: 70 -> 65 right (+4.9 [+.4, +9.6]), error +.024 (.012 to .037).
- It appears at small noise too: half B at s = .05 has 24 -> 16 of 24 right.
- Side 2, normal noise true: 28 of 39 right with and without the choice; lognormal was chosen on 1 of 39. The choice costs nothing measurable there, but 39 sets are few.
- The host slowed from 1.17 to 1.80 during the run, more than the 20% this project allows for a comparison between methods. Both arms come from the same fit, and the two halves of the run show the same harm (26.5 and 25.5 points), so the verdict stands. The normal-only arm had half the time.
- A stress case: it says nothing about how often such noise occurs in real data, where the gain from the choice is not settled.

## Near-tie note as a warning: confirmation on 841,000-841,623 (synthesis 6614895), recounted by the auditor: MARK MET
Rule and near.py unchanged since before the seeds were given; the 148 announced laws, no other. It speaks on 35 of 59 equations that are not right (59%; 80% Wilson .51 to .67, tables resampled .48 to .70; asked >= .40) and on 9 of 87 right ones (10%; .07 to .15 both ways; asked <= .20). When it speaks, the equation is not right in 35 of 44 cases; when it is silent, it is right in 78 of 102. Four of the 9 right ones contain only exact copies of a column, where the line is correct as it stands.
Checked: seeds, counts from the raw notes, "right" against the inputs planted (3 exceptions, all exact copies). Not rebuilt: the grades themselves, since the tables are not on this host.
Limits: new laws in KNOWN tables; silence is no assurance (24 of 102 silent equations are not right); it names the missing term in only 6 of the 59, so it is a warning, not a pointer to the right equation.

## TabPFN beside the others: 60 development sets (23 December)
Predictions from real-data 5f289f4, graded with `family_grade.py`; only the sets of 810,000-810,099 with fewer than 200 inputs, for every method, so nothing here speaks about wide sets. Reference without an equation, outside the ranking. **Not at equal time: 36 of 60 fits took over 120 s, up to 622.** Our version: a331ec8.

| squared error in range, mean | all 60 | 24 in time | 36 late | outside the range, all 60 |
|---|---|---|---|---|
| TabPFN | .071 | .057 | .081 | .416 |
| ours | .101 | .082 | .115 | .257 |
| boom, library of terms | .112 | .075 | .137 | .367 |
| Operon | .115 | .085 | .135 | .343 |
| lasso on x | .126 | .124 | .128 | .365 |
| PySR | .203 | .149 | .239 | .444 |
| true terms known, coefficients fitted | .019 | .015 | .022 | .105 |

- **In range TabPFN predicts better than ours on average**: .028 lower [.002, .069]. Ours is lower on 41 of 60 sets: it loses much on the few where it misses terms.
- Outside the range ours has the lower mean error. No interval computed for that, nor for the 24 sets in time.
- On the 31 purely linear sets lasso (.035) and TabPFN (.049) are ahead of ours (.077).

## New default version (owner, 23 December, 23:26 UTC): a331ec8 + notes/main_next.patch, checked by the auditor. NOT FROZEN
**24 December, 04:15 UTC: OFF THE PROVISIONAL FREEZE LIST. A defect in the sine step, found by search-additive (083ecde, notes/lorentz_trace.md) through VaSST's equations: 62 right of 90 against 78 with a331ec8.** The scan's result replaces the chains' state as a start (`max(new, P.pursue())` in infer.peel) instead of being added, is improved first and can use the whole time when fits are slow (there 1,800 rows).
- **Missed by the auditor.** The check below compared the clean version with the tested code, and both have the defect; the line itself was read, in the patch and in the clean version, and not questioned.
- **What the tests covered: the 240 laws have 300 rows each, the 200 harm sets 50 to 498.** "No harm" holds for up to 500 rows only. No conclusion for larger data was justified.
- The checks below stand as what they are: same answers as the tested code. They are repeated for the repaired version, with a new driver commit.
- TEST 1 has the same range of rows as the harm sets, so it could not show this defect either. The size of the data belongs in the description of every result, and a block with 1,000 rows and more should be considered before the sealed tests.

Patch: synthesis 2795a7f, ce44464459d9e48d; infer.py 2721ab4223848235, model.py 7bf5d9371f612b32. synthesis's own check has passed (24 December, raw rows recounted by the auditor: 80 of 80 pairs without a deadline have the same equation and number of scored states, log posterior within 4e-15; existing tests pass by its report, not repeated here).
- **Read line by line against the tested code** (a331ec8 + combined.patch + prior_w.patch, w = 1/2, 5e8678d607530715): in search and score nothing beyond the two decisions; the experiment's knobs and switches are out, w is an argument. Four callers outside the search still used the old call and stopped with an error (bench_unified.row, new_forms_report, tools_speed/rand_lite, tools_speed/seeds); fixed.
- **Limit:** for w other than 1/2 the inputs outside the pool are proposed at a price 2.1 bits off (w = .115). Proposals only; scores and target exact. As in a331ec8.
- **30 sets (dev_00, 10 debug sets of the breadth block), new against tested code: 29 of 30 the same equation, the same number of scored states in 30.** The other, 839,007, is cut by the clock: with 5 times the time both give the same equation; with a tight limit the tested code differs from itself between two runs (training error .178 and .129).
- **Driver:** `audit/family_drive_next.patch`, on family_drive.py c61aa65fc226ed8d -> 683da5bff1187a06, for synthesis to commit. Ours gets a worktree of its own; the hash of the patch and of every changed file is checked; nothing else changed.
- **dev_00 again for ours, with that driver: 20 of 20 the same equation as the tested code, no failure.** The comparison is with the tested code, not with the stored rows of a331ec8, because the version changed on purpose.
- **Breadth trial again:** 10 of 10 fits of ours in time, at most .6 GB, readable, own training error reproduced, through the grader; all four methods on one set too. No equation or error was looked at except whether equations agree, and the training error of 839,007 for the question above. Rows deleted.
- **Driver committed: synthesis 76d9e00, family_drive.py 683da5bff1187a06.** The other files of the freeze list have the same hashes there. In the provisional freeze list above it replaces 6a5d6dc c61aa65fc226ed8d, and ours is a331ec8 + main_next.patch ce44464459d9e48d instead of a331ec8.
- Before a freeze: the test of the three changes together and the owner's word.

## The three changes together (real-data eca52ba, notes/together.md): recounted by the auditor, NO DIFFERENCE
`audit/together_check.py`, from the raw rows and the data: every one of the 600 equations rebuilt from its printed structure, the evidence and the errors of "many small effects" with own code (Cholesky instead of eigenvalues). Errors agree in 600 of 600 (to 1e-6), leads to 4e-12 nats; shares, winner changes and error tables the same. 12 fits repeated on another host with the clean version + dense5.patch: the same equation and error, lead within .15 nats.
- **The mark was not met, as reported:** with w = 1/2 the printed shares are too low (above 5 / 10 / 20 nats: .87 / .91 / .95 against .78 / .82 / .85). The old numbers must not be printed with the new default.
- What the line is good for at w = 1/2, by my count: following the winner instead of always the equation lowers the squared error by .184 [.140, .236] where many small effects are the truth, and changes nothing measurable where a short law is (.005 [-.007, .019], 95%). In 36 of 200 sets with a short law it still names many small effects.
- w = 1/2 against .115 on these sets: the equation gains .027 [.017, .041] (short law) and .030 [.020, .043] (many effects), the winner .014 [.007, .025] and .004 [-.003, .012]. Open development sets, mostly linear, which favours w = 1/2.
- **To be fixed in dense6.patch: say() prints the measured shares and "52 of 200" for ANY w.** They were measured at one w; shown with dense5.patch: the same sentence at w = .05, .5 and .95. It needs the condition w = 1/2 beside the one on equal odds.
- The rule for the new shares (real-data c4e5303) was written after the normal scale was known and before the log scale; it says so. It cannot be confirmed on the sets it is made from: until a fresh block is run, the new numbers are estimates.

## New shares for w = 1/2 and dense6.patch (real-data 5bc2dc2d): recounted, NO DIFFERENCE
`audit/shares_check.py`: all 600 fits of both scales, leads with own evidence code to 5e-12 nats, errors of the equation (rebuilt) and of "many small effects" 600 of 600; shares by the rule .79 / .84 / .90 / .92 / .93 / .93 above 0 / 5 / 10 / 20 / 30 / 50 nats, equal to the patch; short laws with a lead 36 and 39 of 200.
dense6.patch (9393cd4e0de4bc4c) read against dense5.patch: only the numbers, their description ("estimated, not confirmed") and the condition for printing them. infer.py and model.py unchanged. The sentence was tried: shares appear at w = 1/2 with equal odds only; at w = .05, .95 or odds 3 : 1 it ends with "A short law may still be true."
- Still estimates from the sets they describe. notes/shares_block.md confirms or replaces them; it waits for the repaired search, because the code must be the final one.
- The search changes again (start_fix.patch). dense6.patch must then be applied on it, and the shares belong to a version slightly different from the final one: one more reason for the fresh block.

## The new version on the 103 measured real sets (real-data 5bc2dc2d, 6aff21ce): recounted, NO DIFFERENCE
`audit/real_next_check.py`, own sums from the stored predictions, run by real-data on its host because raw files are missing here (output results/real_next/recount.txt there). Squared error, training mean = 1: old .5476, new .5311, with the line .5138.
- Gain of the new equation +.016 [+.008, +.027]; without the three sets with a non-finite fold of the old version +.014 [+.006, +.025] (95%).
- **Not everywhere: 500 to 999 training rows, 12 sets, -.016 [-.039, +.002]** (1 better, 5 worse by more than .02). 500 rows and more with up to 12 inputs, 25 sets, the case where the sine step runs over all inputs: +.002 [-.006, +.014], no gain shown. Both cuts were made after the result.
- At most 1,200 training rows, the unrepaired version, sets looked at many times: a check for harm, no proof of a lead.

## Version proposed for the freeze: main_next3 (25 December); trial of its driver: PASSED
**Ours:** a331ec8 + notes/main_next3.patch (synthesis 9d07fcbd, cddf69f06966f71e): infer.py 5e8f56a09b370a60, model.py 7bf5d9371f612b32, bench_unified.py 693ac486db63446d, near.py f6c3188fc3f7f7c3; joined 920c437e017543ed. Every part approved by the owner as default: combined search and prior share 1/2 (23 Dec), line on many small effects (24 Dec), repair of the time limit and near-tie note (25 Dec).
**Driver:** family_drive.py e5a20f5939f5bb97 = synthesis 76d9e00 + audit/family_drive_next3.patch. PySR, Operon, linear packages, shard script and grader as in the provisional list above. In that list it replaces family_drive.py c61aa65fc226ed8d and 683da5bff1187a06.
**Trial, only our method, rows read by the auditor (open sets):**
- dev_00, 20 sets: all finished, 20 of 20 equations and numbers of scored states equal to those of main-next through the old driver; every printed equation gives the error of the fit; all pass the grader. The part counted as drifted (host factor 3.43 to 4.19), so the driver began again by itself, as it should; the repeat was stopped by the auditor.
- Breadth debug set, 10 sets: all finished, at most 111 s and .6 GB; every printed equation gives the error of the fit. Not graded this time: the generator of that block is encrypted until the test. Stopped before the closing speed measurement.
- Files the patch adds are now checked by hash as well.
**Known limits, to stand beside any result:** some large laws with many rows (VaSST's FCE and CL) are found less often than by a331ec8; the time limit decides many fits at 1,800 rows; TEST 1 has at most about 500 rows and says nothing about that.
**Not done:** the freeze itself. It needs the owner's word, and so does every sealed test. No sealed set has been drawn or opened.

## FROZEN, 25 December: final-v3; tests no. 2, 3 and 4 entered before the draw
**Owner's word** (coordinator's chat, 25 December, 17:54:45 UTC, read there by the auditor): "Ok seal and run final comparison", in answer to: "Should I lock this version on a new branch `final-v3` in eml_solomonoff_induction and then run the sealed test once on all 560 data sets?" It covers the freeze and one run of these three blocks. Not covered: random laws TEST 1 (880,000-359), the semi-synthetic block, the sealed half of the real data, a merge into graph-v2.

**Ours:** branch final-v3, commit 9990795c. Checked: its tree (35500e0b) equals a331ec8 + main_next3.patch exactly. No change of the method after it without a new sealed block.

| part | commit | sha256, first 16 |
|---|---|---|
| infer.py / model.py | final-v3 9990795c | 5e8f56a09b370a60 / 7bf5d9371f612b32 |
| bench_unified.py / near.py | final-v3 9990795c | 693ac486db63446d / f6c3188fc3f7f7c3 |
| notes/main_next3.patch | synthesis 8fb433ad | cddf69f06966f71e |
| family_drive.py (ours, PySR 30 and 120, Operon 30) | synthesis 8fb433ad | e5a20f5939f5bb97 |
| family_arms.py / family_shard.sh | synthesis 8fb433ad | 55775862330f6013 / 2fcdc436479a227e |
| new_law_env: setup.sh / requirements.txt / julia_Manifest.toml | synthesis 8fb433ad | f03b6186d8ddaccd / 7790ff9c1bb6ebed / 9389ee2154e93a8e |
| family_lin.py / family_lib.py (14 linear arms) | grid-linear bcefe73 | 201dda44f3832aed / 5f4b90d3dd93c4db |
| lin_env.sh / lin_env.lock | grid-linear bcefe73 | 60816bf2dce33260 / f37632dfa1b57899 |
| family.py / family_dense.py | grid-audit | 33412b388eeb2c08 / c8a6d2e6b6064957 |
| family_b.py, plain / encrypted | grid-audit | fb6c8e8738110e2a / 195e85a1910fe0db |
| family_block.py / family_grade.py | grid-audit | a2330ca1d5328efd / 94b42650898c7d0b |
| family_floor.py / posterior.py | grid-audit | c18a38617ffefb2e / 23111c23ac4751ad |
| new_law_run.py (reads equations) / pick_check.py | grid-audit | 475989a0223a152f / 256b495fe41c6f2c |

Drawn with Python 3.13, numpy 2.5.5, scipy 1.18.1; graded with sympy 1.14.0.

**Fixed, as written above:** both main goals side by side, verdicts by the 95% interval, minimum amounts 3 points and .01; all picks of a rival; the three blocks on lines of their own, never pooled; a lead of no. 2 that no. 3 does not show is "inside our recipe only". Ours enters with its printed equation only; no prediction pick was declared.
**Not in this run:** BMS and SISSO++ (the side group for p <= 50) have no frozen driver here, so nothing is said about them. VaSST and TabPFN are no part of it either.
**Grading:** once, when every row of every arm is there. Nobody opens a row before. A failed, late or missing-equation fit counts as error 1 and not right, for every method alike.

**Drawn 25 December, after the entry above was pushed (eb13544).** `data_family_test/`: 28 files, X and y only (test1 18, breadth 5, dense 5). sha256 of the hash lists: test1 5ae1df70cf0213bf  breadth f64539398136f0a2  dense fccb95135b24e726  . `audit/family_out_check.py`: all 560 sets complete and finite, no other array in the files, every seventh set drawn a second time and identical. The auditor has looked at no value, equation or truth.

### Addition, 25 December, 18:05 UTC: side group BMS and SISSO++ (after the draw, before any fit)
Owner, 18:01:56 UTC in the coordinator's chat, after being told that the two are not in the run: "Add those packages?" The coordinating session took it as a wish to add them; so does the auditor. This replaces "Not in this run" above for these two. It is an addition made after the draw and is called that wherever it is reported.
- **Sets:** all with p <= 50, the limit written down on 23 December: 129 of test1, 26 of breadth, 23 of dense. No other choice of sets.
- **Settings:** those of test no. 1, no tuning; the same time limit, speed correction, memory rule and drift rule as the others. The driver is tried on dev_00 and the breadth debug sets 839,000-009 only.
- **Order:** the auditor reads the driver and enters its hash here BEFORE any row of the test, of any package, is opened. The grading waits for that at most 24 hours after the last main row; without a frozen driver by then the side group is dropped from this test. Its rows may arrive after the main grading: the driver cannot be changed any more, and the grader is the same.
- **Reading:** ours against each of the two on these sets only, both main goals, 95% interval, on a line of its own. It changes no main verdict. With 26 and 23 sets breadth and dense can show only large differences. A package that fails on most sets is reported as not running here, not as beaten.

**Runners:** up to 30 hosts, owner's word 18:01:36 UTC ("Use up to 30 sonnet branches"). More hosts change only the waiting time. The assignment file is checked by the auditor before the first shard.
- **Trial sets widened, 25 December, before the driver exists:** only 3 of 839,000-009 have p <= 50. `data_family_trial/side_00.npz` holds X and y of all sets of 839,000-839,099 with p <= 50 (test seeds of the generator, they count for nothing). Trials: these and dev_00.
- **Settings accepted in advance:** BMS with both repairs of notes/bms_sign.md, and for more than 4 inputs the rule written before this test (prior file with the smallest number of inputs >= p, 39 above that; at most 10 constants). SISSO++'s smaller setting asks for at most a third of the available features at every number of inputs, not only at 1 and 2: this repairs our adapter, which crashed in test no. 1. Its main fit, step down and cross-validation all count in the 120 s, as there.

### Assignment FROZEN, 25 December, before any fit (synthesis 98901c4c)
notes/family_shards.tsv b84e791bc262da8a, rule for moving in notes/family_run.md 833e18c2c798cc2e. Checked: 224 jobs = 28 files x 4 shards x (sym, lin), every one once; 28 hosts with 4 + 4 each, 2 spares; drivers 8fb433ad, data fc15f5d. A shard moves only if its host has not started it, drifted twice on it, or is gone; never for a result. At the grading every later version of the list is compared with this one, move by move. family_host.sh 0bb2082083935c8f only sets up and watches; family_collect.py fd8c9420585e845f shows counts, statuses and speed, no equation and no error.
- **SISSO++, time per setting (search-additive, 25 December, 18:11 UTC; accepted before any equation was seen, from seconds and exit codes of 7 open sets):** the main fit of each setting (2, 1, 0 in this order) gets at most a sixth of the time that is left, then the next smaller setting. Reason: the cross-validation repeats the main fit five times, so a longer main fit cannot finish within the limit; in the old order the first setting could use up all 120 s and the step down never happened. In test no. 1 (1 to 4 inputs, at most 16 s) this made no difference. It departs from test no. 1 in favour of the package; it can cost a main fit of 20 to about 25 s its larger setting. Everything counts in the 120 s as before; the setting used is stored in every row. The counts of both orders on the trial sets are reported, they no longer decide.

### Side group FROZEN, 25 December, 22:30 UTC, before any row of the test exists (search-additive 54107414)
| part | sha256, first 16 |
|---|---|
| family_side.py (driver, imports new_law_drive.py ad0d5b1f945c16ab of synthesis 8fb433ad) | 8e5e5b5c8d36ce95 |
| family_side.sh (host script) | cc3a6ff007e383e0 |
| audit/side_grade.py (selects the sets, calls the frozen family_grade.py) | af511a50fc947d16 |

- Read by the auditor against new_law_drive.py and sisso_dims.py of test no. 1: the changes are those accepted above and two more.
- **BMS, 17 and 18 to 50 inputs: accepted.** Checked in BMS's own folder: there is no prior file with at most 10 constants for these sizes (17 inputs: 14; above: only 39 inputs with 39 constants). The nearest file with 10 constants in the fit is what the grid used. With 9 inputs the file has 9 constants.
- **SISSO++, second repair at the smaller setting: accepted** (the count of features asked for a storage level that does not exist there and crashed: our adapter's fault). Six text replacements in the worker, each must match exactly once.
- **Two picks for SISSO++:** size by cross-validation as in test no. 1, and lowest BIC. "Ahead" needs both. BMS has one equation.
- Trial, statuses reported by search-additive: 40 of 40 fits ok for each package, none late, all printed equations give the package's own error. **So both can be compared fairly at these sizes.**
- **Grading:** the frozen grader stops when an arm lacks sets of a block, as these always do. side_grade.py replaces "all sets" by "all sets with p <= 50" and calls the same functions; checked on dev_00 with made-up rows: same grades as the main grader, stops at a missing set and at a set too many. Only the two main goals.
- **Host:** search-additive's own, although that session also works on our method: the method, the driver and the list (28 files, one run each) are frozen, its log shows statuses and times only, no row is opened, and a file is repeated only after drift.

### Departure during the run, 26 December, about 02:17 UTC: fewer hosts
Owner, 02:17:01 UTC in the coordinator's chat: "See if you can lower the total sessions to 15. I want to free up some." The coordinating session archived final-01, 04, 06, 09, 10, 13, 15, 16, 17, 19 and 21-28 and kept 02, 03, 05, 07, 08, 11, 12, 14, 18, 20. The rule says "gone" after an hour without an answer; here a host is gone by order.
- Chosen by the number of pushed jobs, that is by how fast a host was. Nobody had opened a row, and no set, package or result played a part.
- Jobs already pushed by an archived host count as they are. An unfinished job is repeated whole, with every method of that job, on a kept host; its partial rows are lost and never compared.
- The list of moves is one commit of synthesis; at the grading each move is checked against the pushes: no job that was pushed complete may move.
- **Moves checked** (synthesis edbce26c, list f7d0c32fa4c39149, `audit/moves_check.py`, file names only): 224 jobs, each once; 109 moved, all from the 18 stopped hosts to the ten kept; none had been pushed complete by its old host, none was pushed by two hosts.

### All rows in, 26 December, 04:50 UTC; settled BEFORE the grading
- **Main run** (synthesis d2528def, results/family_test, sha256.json 7c43637575211607): 224 jobs, 10,080 rows, 18 arms on all 560 sets. Every file equals the one on its host's branch; every row has the right block and set; no drift over 20%; no job by two hosts. Second move: sym breadth_01 1/4 after two drifts. **Not ok: 1 crash of ours (830079). Over 125 s: 4 fits of PySR 120; they count as failures by the rule.**
- **Side group** (search-additive 57a2f8d1; test1_02, test1_13, dense_01 on final-11): 356 rows, all ok, none late.
- **Do the printed equations give the package's own training error?** All 559 of ours, all of Operon and SISSO++; the exceptions:
  - PySR 820012, 820063, 820101, 820181, 820273: false alarms of the check script, which declares every input positive and turns sqrt(x^2) into x. The grader reads them right (ratio 1.0000).
  - PySR 120, 845033, default pick: the printed equation has .88 times the package's own error (deeply nested, computed in single precision). Graded as printed; the length pick is right.
  - BMS 845005: fac of a negative number is 0 in BMS; our reading gamma(z + 1) gave 103 times its own error. Repaired in `audit/side_arms.py` for this row, in BMS's favour, before the grading; it now agrees to 1e-9. No other BMS equation has a factorial.
