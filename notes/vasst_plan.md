# Direct comparison with VaSST (arXiv 2602.23561): plan and marks, committed before any fit
**State: the owner allowed the repository on 23 December; its code is a read-only checkout outside this repository, commit 5111a6b, unchanged.**

## Data (vasst_data.py), 240 sets
| block | sets | what |
|---|---|---|
| paper | 90 | its six equations (two simulations, CL, CPE, FCE, FTC), noise sd 0, .1, .2, five seeds; 2,000 rows, 1,800 to train on; RAW inputs |
| grouped | 60 | the same rows of the four Feynman laws, inputs grouped as in the paper (GROUPS in vasst_data.py); the simulations have no groups |
| few | 40 | family sets with at most 12 inputs, the first 40 of 810,000-299 and 810,500-999 |
| wide | 10 | the first 10 of the same with more inputs than rows |
| laws | 40 | the first 40 of the 205 laws without sin / cos |
- Only 7 of 810,000-099 have at most 12 inputs, so the range is wider than asked; 810,300-499 (final block) is left out, not even drawn.
- The Feynman data are drawn here from the ranges of that database (every input 1 to 5, as I know them; to be compared with the published table), not its files. In the paper the permittivity is a constant; here it is an input, the harder and usual form.
- Noise in CL: sd .1 and .2 against a law of sd .084, so the noise is larger than the signal. Reported per equation, not only pooled.
- Errors are measured on 2,000 fresh points against the NOISELESS law, in range and in the next half range above it. The paper reports RMSE on the held-out 10% with noise; that is reported as well.

## Methods
1. ours, default settings, nothing tuned on these equations (a331ec8; again on the version that is kept).
2. VaSST as in the paper: K = 3, D = 3, AdamW 5e-5, 2,000 steps, 8 samples, tau 1 to .5 in 1,500, its operators. Draws and ranking: the paper says 2,000 draws and least in-sample RMSE; the coordinator reads 5,000 draws and another score in the code (code). Both picks are reported.
3. VaSST with our wall time: restarts or more draws until our time on the same set is used up.
4. VaSST with 0 training steps, the same draws: what the variational part contributes.
5. PySR, length pick, where stored rows exist.
Its code unchanged. If it needs scaled inputs, both are run and its better one counts, stated. One process and one thread per fit, three at a time, same host for all.

## Measures and marks
Right equation (one grader for all: structure, constants refitted, so .0794 for .0796 is right), relative squared and absolute error in range and beyond, length (symbols of the printed equation), seconds.
- **few, wide, laws:** data sets are independent: posterior of the difference, flat prior, 95% interval, amounts .01 and 3 points (rule for rivals). Each block on its own; with 40 sets only large differences can be shown.
- **paper blocks:** only six laws, five seeds each: counts per equation and noise, NO interval over the 90 sets, no verdict from them alone.
- Training against no training: a claim only if it shows on every one of at least three equations and five seeds.
- Reported whatever comes out, also where VaSST is better. No statement about the paper's own claims before the code has been run here.

**Expected, written before any fit:** ours right on sim1, CPE, FCE, FTC and on CL without noise; doubtful on CL with noise and on sim2 (narrow ranges: other forms may fit as well). VaSST with depth 3 can write all six; on wide sets three trees cannot hold more than a few terms, so it should be far behind there; that is a limit of its settings, not of its idea.

## Added 23 December, before any graded row
- **Groups:** read from the expressions printed in appendix K, by the coordinator for CL, CPE and FTC and here for FCE (q E, B v / E, theta; tables K.7 and K.16). The text of the paper does not state them. Each set of groups can write its law exactly (checked by the grader); equations are put back into the raw inputs before grading.
- **A second, lenient measure:** relative squared error in range below 1e-4, whatever the form. Reason: in tables K.14 to K.17 the best expression for FCE carries an extra term (.318 sin(..)) and the one for CL with noise too, so the paper's "recovered" is wider than our "right equation". Both are reported for every method.
- **Seeds:** the coordinator's runs without training used generator seeds 0, 1 and draw seeds 100, 101; ours use others (from 1,000).

## Our arm: result (a331ec8, 240 sets, one fit each, no failure; results/vasst_ours_a331.txt; no VaSST row exists yet, so nothing here compares the methods)
"Close" = relative squared error in range below 1e-4.
| block | sets | right equation | close | median seconds |
|---|---|---|---|---|
| paper, raw inputs | 90 | 78 | 83 | 125 |
| paper, grouped inputs | 60 | 60 | 54 | 112 |
| sparse linear, p <= 12 | 40 | 29 | 3 | 8 |
| wide, p > N | 10 | 6 | 1 | 5 |
| nearly linear and other laws | 40 | 31 | 36 | 72 |
Wrong on the paper block: CPE 8 of 15, sim1 4 of 15 (cos in place of a square, only with noise). CL, FCE, FTC, sim2: 15 of 15 each.
- **CPE is a search failure:** 3 of 5 noiseless sets end at the time limit (200 s) with a longer expression that carries small extra terms, although the exact law is shorter and fits exactly. With grouped inputs 15 of 15.
- The expectation written before was wrong twice: CPE was expected right; sim2 and CL with noise were called doubtful and are 15 of 15.
- CL with noise .2: right form 5 of 5, but close 0 of 5: the noise is larger than the signal.
- "Close" is strict for the family blocks (noise .1 to 1): a right equation there usually misses it.
- The family and law blocks are open development sets on which our method was developed; a comparison there favours us. The paper's equations were not used for development on this branch.
- Seconds: three fits at a time, one thread each.

## The VaSST arms, fixed before any of their rows was graded over the sets (vasst_run.py)
Checked in its code: H.1's settings are not its class defaults, so they are passed (its operators without `inv`, prior variance 10, 2,000 steps, ...); torch 2.16 on CPU, float32 as in its example.
| arm | training | draws |
|---|---|---|
| paper | 2,000 steps | 5,000 |
| untrained | 0 | the same 5,000 seeds, same start values |
| untrained, our time | 0 | until our seconds on the set are used (at least 5,000) |
- **Our time without training:** its 2,000 steps take about 220 s at 1,800 rows and 160 s at 150 rows x 300 inputs, more than ours on nearly every set (median 125 s on its equations, 8 s on sparse linear). So "the same time" can only be given to its draws; the arm "paper" has MORE time than ours.
- **Picks:** lmpse (its repository's score, all draws) and rmse (the paper's rule, first 2,000 draws). Both are reported.
- **Scaled inputs:** its own option standardize_xy, for training too. Untrained on all sets; trained on few, wide, laws. It centres, so product laws cannot come out in their own form; on its own equations the trained arm uses raw inputs, as the paper does. The better of raw and scaled counts, per block, stated.
- **Errors:** from its own evaluator (float32, safe functions, tanh limit at 1,000 after every node). The printed equation without that limit can be far off (1 against .0044 on one set), so its own evaluator is the favourable choice for it. The text form was checked against it.
- **A third measure, for all methods, added now:** right equation after dropping summands that move the prediction by less than 1% of its spread (main_terms). Reason: VaSST always returns an intercept and three trees and cannot drop one, so with noise a small extra term is certain and "right equation" alone would be nearly 0 by construction on one-term laws.
- Seeds 1,000 + index of the set, draws from 101,000.
- Seen while testing: its published example reproduces (right law on top, RMSE .101). Bound from the settings: AdamW moves a parameter by about the learning rate per step at most, so 2,000 steps x 5e-5 = .1 in a logit at most. The change is recorded per fit (`moved`). What that does to the answers is what "paper" against "untrained" measures; no claim before that.
- **A third pick, added after the first 3 sets, before the full run (which was restarted):** its score overflows in float32, its default, when two of the three trees are equal: on sim1 it gives 28,479 to (x2, x2, x0), training error .30; the same function in double precision gives -514, and 2,908 to the right law. So its repository's ranking picks a poor equation there because of rounding, not because of its rule. `lmpse64` = its score function in double precision on the same draws (the 100 best sound draws by each of its two rankings). All three picks are reported; lmpse64 is the one to judge its rule by. A row counts as `broken` if its float32 score is above the most that exact arithmetic allows for its own training error. The rescoring is not counted in its seconds.
- Order of the runs: untrained arms, then training block by block: paper, grouped, few, laws, wide.

## Untrained arms on its own equations (blocks paper and grouped; results/vasst_untrained_paper.txt)
Things to look at, not conclusions: its method as published (2,000 training steps) has not run yet. Counts only, no intervals.
Right / main / close. "Our time" = draws until our seconds are used. Its picks: lmpse64 and rmse; raw inputs (better than scaled here, except in `main` for lmpse on grouped at 5,000 draws, 6 against 5).
| block | ours (a331ec8) | untrained, 5,000 draws, lmpse64 / rmse | untrained, our time, lmpse64 / rmse |
|---|---|---|---|
| paper raw, 90 | 78 / 83 / 83 | 2 / 9 / 11, 2 / 2 / 3 | 9 / 20 / 24, 5 / 21 / 27 |
| paper grouped, 60 | 60 / 60 / 54 | 0 / 8 / 7, 0 / 5 / 5 | 0 / 31 / 34, 0 / 31 / 35 |
- **"Right" is nearly 0 on grouped by its form** (first written "0 by construction", which was wrong: the trained arm later got 1 of 60, a noiseless set where the extra trees have weights near 1e-7 and the grader ignores them): it always returns an intercept and three trees, these laws have one or two terms. `main` is the fair count.
- **Its repository's score** (lmpse) is above the exact maximum in 32 of 90 (raw, 5,000 draws), all of them on sim1, sim2 and CL; on sim1 and sim2 in 30 of 30. More draws make that pick worse where it happens (CL, FCE).
- **Our weak spot:** CPE raw 7 of 15 right (main 12); it has 0 there in every arm. sim1 at our time: main 10 against our 11, close 13 against 14 (superseded: with the full time it is ahead of us, see the correction at the end).
- **Noise-level caveat:** its better pick on `close` is rmse, chosen by training error only.
- **Change to the grader, made after the run and before this table was seen** (it stopped on the first such row): 16 of 1,350 printed equations contain log(x - x) or a / (x - x), undefined as printed. They are graded with the constant its own evaluator uses there (log 1e-6, or +-1,000). None of the 16 is right; three count as `main` because of this rule (grouped CPE/0.0/4, our time, all three picks), so without it those cells are one lower; errors were always from its own evaluator.
- The run stopped at the 2 hour limit of its task after 182 of 240 untrained sets and was resumed; whole sets only are written, so nothing is lost or doubled.

## Its published method (2,000 training steps, 5,000 draws) on its own equations, raw inputs, 90 sets (results/vasst_trained_paper.txt)
Settings read again from appendix H.1 and equal to ours (AdamW, 5e-5, 2,000 steps, S = 8, clipping 1).
| pick | trained: right / main / close, error | untrained, same draws' seeds |
|---|---|---|
| lmpse64 | 2 / 9 / 11, .166 | 2 / 9 / 11, .166 |
| rmse (paper's rule) | 2 / 2 / 3, .186 | 2 / 2 / 3, .185 |
| lmpse (repository) | 0 / 0 / 0, .250 | 0 / 0 / 0, .245 |
- **Training changes almost nothing at these settings:** the same three trees in 84, 83 and 80 of 90 sets, no parameter moved more than .08, median 149 s against 12 s. Shown on 6 equations x 3 noise levels x 5 seeds. It says nothing about other settings (a larger learning rate was not tried, by rule).
- Ours on the same sets: 78 / 83 / 83 (a331ec8), 62 / 62 / 74 (new defaults).

## Untrained arms on few, laws, wide (results/vasst_untrained_rest*.txt)
Both our versions are ahead by more than the minimum amounts (.01 and 3 points, 95%) of every untrained arm, with raw or scaled inputs, by lmpse64 and by rmse. These blocks come from our own open development sets, which favours us; trained arm still to come.

## Our new defaults (main-next e2aeead6, w = 1/2 + combined search) against a331ec8, right of
| block | a331ec8 | new defaults | relative error in range |
|---|---|---|---|
| paper raw, 90 | 78 | **62** | .0003 -> .0019 |
| grouped, 60 | 60 | 60 | same |
| few, 40 | 29 | 29 | .074 -> .055 |
| laws, 40 | 31 | 30 | same |
| wide, 10 | 6 | 7 | same |
- **A loss on paper raw:** FCE 15 -> 5, CPE 7 -> 4, CL 15 -> 12; none gained. The runs were on different hosts at different times and more fits reached the 200 s limit (44 of 90 against 31), so the size is not settled.
- **Not only the clock:** the three CL losses ended before the limit. CL/0.2/1 repeated here, one host, one at a time (vasst_lost.py): at w = 1/2 the wrong exp(linear sum) has log posterior 304.4, the true law 302.3; at the old share 302.0 against 302.8. There the PRIOR does it, and new code with the old share returns the right law.
- FCE and CPE: 13 losses, all at the limit in both versions; the noiseless ones cannot be the prior (long sums that fit worse than the exact law), so a search that did not get there in time. The same three-arm test is running on 11 of them and the other two CL sets.

### Criteria for the cause, fixed before any row of the three arms on FCE and CPE was seen (seen: CL/0.2/1 and CL/0.2/4, both "prior")
Three arms in turn on one host, 45 sets (FCE, CPE, CL): old = a331ec8, half = main-next, own = main-next with the old share. T = log posterior of the true law (best of its usual writings, or of a right answer of any arm if higher), P = that of half's answer, both by main-next's model at w = 1/2.
Per set, only where old is right and half wrong ON THE SAME HOST:
1. **prior:** P > T. The model prefers the wrong equation; no search could repair it.
2. **new search:** T > P, and own is wrong too.
3. **share steers the search:** T > P, and own is right.
4. In 2 and 3 half is run again with three times the budget (600 s). Right then: "needs more time"; still wrong: "misses it".
Sets lost in the first comparison where old is wrong too on this host, or half is right: "not repeated", the clock or the host.
Over the sets: a cause is THE cause if it holds in at least two thirds of the repeated losses, else "mixed"; "only the clock" if fewer than 5 of the 16 losses repeat, or at least two thirds of them fall under "needs more time". Counts are always given, for both hosts. Whether half is behind old at all: posterior of the difference in right answers on the 45 sets, 80% interval (own versions), flat and sceptical prior.

### The prior alone, no search (vasst_prior.py, results/vasst_prior.txt): the 16 lost sets
- **CL, 3 of 3: the prior prefers the wrong equation** at w = 1/2 (by 2.1, 1.4 and 3.0) and the true law at the old share (by .8, 5.1, 3.4). Four plain inputs gain 1.47 each (5.9), a root that is no plain input loses .57. The evidence of the two is close there: noise .2 is large for this law.
- **FCE and CPE, 13 of 13: the true law has the higher posterior** under both shares, so the search missed it. In 9 this is a bound (evidence of the printed equation, constants and symbols free). In 4 (FCE/0.0/3, 0.1/2, 0.1/4, 0.2/1) the bound does not decide; there it rests on charging the printed equation for its constants: true law ahead by 12.9, .6, .7 and 16.1 with all its operators and inputs still free of charge.
- Which change made the search miss them (combined search, share, or time) is what the three arms are for.

### Three arms, second host, 7 of the lost sets so far (results/vasst_lost_host1.jsonl)
| set | old | half | own | true law ahead at w = 1/2 | cause by the rule |
|---|---|---|---|---|---|
| CL/0.2/1, 3, 4 | right | wrong | right | -2.1, -1.4, -3.0 | prior |
| FCE/0.0/2, 0.1/2, 0.2/3 | right | wrong | wrong | 118, 166, 218 (corrected, see below) | new search |
| CPE/0.0/2 | right | wrong | wrong | 21? | new search |
- `own` returns (nearly) the same wrong equation as `half` on those four, so the share is not involved. This agrees with search-additive's trace (083ecdea: the sine scan replaces the chains' state as first start of the climb and uses up the time). Repeats at 600 s not run yet.
- **Noise of the three CL losses against the law's own spread (sd): 218%, 243%, 237%** (noise .2, law .092, .082, .084); the true law itself explains 18%, 12% and 17% of the variance. So the prior decides there because the data hardly do.

### Three arms, synthesis's host, Lorentz force, 15 sets (its 9ed7e370; results/vasst_cause_fce.txt)
Right: old 15, half 5, own 4. **All 10 repeated losses fall under "new search"**: own is wrong too, and the true law is ahead at w = 1/2 by 90 to 647. The share changes one set (0.1/3: half right, own wrong). half minus old -61.5 points, 80% [-76.8, -43.4]; the sceptical prior (made for small changes) leaves it at -4.9, open: it does not fit a loss of this size, both are given as committed.
- Three arms at the same moment, but a slow, uneven host (factor 1.36 to 1.96): not pooled with the second host. All 45 fits reached the limit.
- **Correction:** the margins first given for the second host (407, 103, 1,268) were too large. Scoring a graph again starts its constants at fixed points and misses the optimum of long equations; the fit's own value is used now, "?" where a row lacks it. No cause changes. The four sets that rested on an estimate (0.0/3, 0.1/2, 0.1/4, 0.2/1) are now settled by fits: ahead by 129, 166, 90 and 101.
- CPE/0.2/3 on the second host: half is right, so that loss is "not repeated" there.
- **Dropped by the coordinator (04:26 UTC), after the Lorentz rows were seen:** the 600 s repeats of rule 4, because a fix of the sine scan is on its way. So "needs more time" and "misses it" are not told apart. The second host stops after 8 sets (3 prior, 4 new search, 1 not repeated); the 45 sets on synthesis's host are finished as planned.

### Three arms, synthesis's host, potential energy, 15 sets (its 004ed0a6; results/vasst_cause_cpe.txt)
Right: old 7, half 4, own 4; 8 wrong in all three. The 3 repeated losses (0.0/2, 0.0/4, 0.2/3) are all "new search", true law ahead by 205 to 272. half minus old -17.3 points, 80% [-32.6, -5.3] flat; -4.3 [-9.5, +1.5] sceptical. Host factor steady at 1.3; 44 of 45 fits at the limit.
**FCE and CPE together: 13 of 13 repeated losses are the new search, none the prior or the share.** CL is still to come from this host.

## Trained arm on grouped (60, raw) and few (40, raw and scaled): results/vasst_trained_grouped_few.txt, vasst_trained_few_intervals.txt
| block | pick | trained: right / main / close, error | untrained, 5,000 draws |
|---|---|---|---|
| grouped | lmpse64 | 1 / 8 / 7, .075 | 0 / 8 / 7, .074 |
| grouped | rmse | 1 / 5 / 5, .104 | 0 / 5 / 5, .106 |
| few raw | lmpse64 | 6 / 9 / 1, .144 | 5 / 9 / 1, .145 |
| few scaled | lmpse64 | 5 / 8 / 2, .135 | 5 / 10 / 1, .136 |
- Ours: grouped 60 / 60 / 54, error .0005, both versions; few 29 / 29 / 3, error .074 (a331ec8) and .055 (new defaults).
- few, ours minus trained VaSST, its better case each time: error +.062 [.021, .102] for a331ec8, +.080 [.051, .114] for the new defaults; main +48 points [32, 64], both. Ahead by the amounts at 95%, on our own development sets, which favours us.
- Training again changes little: the same three trees in 42 to 46 of 60 and 32 to 35 of 40, no parameter moved more than .1.

# FINAL COMPARISON WITH VaSST (240 sets, all fits done, none failed)
VaSST = its code unchanged (5111a6b), its published settings (2,000 steps, 5,000 draws). For it the better pick (lmpse64 or rmse) and the better of raw and scaled count, per block and measure. Cells: right / main / close, mean error in range. Tables: results/vasst_final.txt, vasst_final_intervals.txt.
| block | ours a331ec8 | ours, new defaults | VaSST trained, best per measure |
|---|---|---|---|
| its equations raw, 90 | 78 / 83 / 83, .0003 | 62 / 62 / 74, .0019 | 2 / 9 / 11, .166 |
| its equations grouped, 60 | 60 / 60 / 54, .0005 | 60 / 60 / 54, .0005 | 1 / 8 / 7, .075 |
| few, 40 | 29 / 29 / 3, .074 | 29 / 29 / 3, .055 | 6 / 9 / 2, .135 |
| laws, 40 | 31 / 31 / 36, .0002 | 30 / 30 / 35, .0002 | 3 / 4 / 8, .066 |
| wide, 10 | 6 / 6 / 1, .458 | 7 / 7 / 1, .460 | 0 / 0 / 0, .666 |
Posterior of the difference (flat, 95%), few, laws, wide: both our versions ahead by the amounts (.01 and 3 points) in every case, trained or not, raw or scaled, either pick. The smallest lead in error: few +.062 [.021, .102], laws +.063 [.041, .106], wide +.201 [.093, .363] (a331ec8, trained). Its own equations: counts only, as planned (5 repeats of 6 laws are not 90 independent sets).
- **Its best arm is not the published one:** without training, given our seconds for draws: its equations raw 13 / 25 / 27, .094; grouped 0 / 31 / 35, .009; laws 3 / 6 / 11, .023; few 6 / 9 / 1, .124 (after the correction below). Still behind on every block, **but ahead of us on one of its laws, sim1** (see the correction).
- **Training at the published settings changes almost nothing** on any block (same three trees in 70% to 100% of the fits, by block and pick; no parameter moved more than .1).
- **Its repository's float32 score** breaks (above the exact maximum) in 32 of 90 of its own raw sets and 28 of 40 laws; it is not used above.
- **PySR, stored rows on the same sets, its length pick:** laws 31 / 31 / 37, error .00003: level with ours (right -0 points [-8.6, +8.6]; error difference .0002, far below the amount). wide 3 / 3 / 1, .455 (10 sets). few: only 7 of 40 sets have rows, not judged. On VaSST's equations: last section. So being far ahead of VaSST does not mean being ahead of PySR.

**Choices that favour us:** few, laws and wide are our open development sets; one grader and one set of measures, written by us; our prior and grammar were developed on data like these. **Choices that favour VaSST:** its better pick and better scaling counted after the fact; more seconds than ours on few and wide, and on its equations; its score repaired in double precision; undefined equations graded with its evaluator's constants; `main` forgives small extra terms; its own operators, data ranges and noise levels.
**Not shown:** other training settings of VaSST; a GPU; its results as printed in the paper, not compared here.

### Coulomb, 15 sets, and the cause over all 45 (synthesis f27fe720; results/vasst_cause_all45.txt)
Coulomb: old 15, half 12, own 15; the 3 losses (0.2/1, 0.2/3, 0.2/4) all "prior".
All 45: old 37 right, half 21, own 23. **All 16 losses of the first comparison repeat: 13 new search, 3 prior.** 13 of 16 is more than two thirds, so by the committed rule the new search is THE cause; not "only the clock". half minus old -34.2 points, 80% [-43.8, -25.2] flat, -11.0 [-16.8, -4.3] sceptical: behind in both. These 45 are the three laws where losses had been seen; the other 45 raw sets had none.

### Correction (after the final table): our seconds were counted too low on 55 of the 240 sets
Where every y is positive our program fits two noise models, half the budget each; `secs` in our rows is the reported one only (found through synthesis's `wall`). Affected: sim1 15, CL raw 5, CL grouped 5, laws 27, few 3.
- The arm "untrained, our time" got too few draws there, which favours us. It was run again on these 55 sets with 200 s, our whole limit (an upper bound of our time, so in VaSST's favour), same seeds. The other arms and our own answers do not depend on it. Check: all 330 repeated 5,000-draw rows give the same equation as before. Rows: results/vasst_untrained_200s_graded.jsonl; the tables in results/vasst_final*.txt now use them (the first table above, "Our time", keeps the old counts).
- **Result on sim1 (x1^2 - x2 + x3^2/2, 15 raw sets): VaSST without training, score in double precision, is ahead of us:** right 13 (was 9) against 11, main 15 (was 10) against 11, close 14 each. Both our versions miss the same 4 sets (0.1/2, 0.1/3, 0.2/0, 0.2/3): we print a cosine and a constant in place of one square. Its other pick (rmse) is behind us: 2 / 6 / 12. Its model always has an intercept and three trees, which is the form of this law. Counts on one law, no interval.
- Elsewhere (lmpse64, right / main / close): CL raw 5 sets and CL grouped 5 sets unchanged; laws 27 sets 1/1/6 -> 1/2/8; few 3 sets 0/1/0 -> 1/1/0. By amounts at 95% we stay ahead of this arm on few, laws and wide, in both measures; the smallest lead in error is laws +.022 [.014, .033].
- With its repository's float32 score more time makes CL worse (grouped, 5 sets: main 2 -> 0).
- Our median seconds in the tables are too low for the same reason.
- "The three CL losses ended before the limit" was said from `secs`. For these three it holds: some y are negative, so there is one noise model, and synthesis's wall equals secs.
- In a message to the owner "35 of 60" was given for the untrained arm on grouped; that is the count for close. The count for main is 31.

### PySR on VaSST's own equations, all 150 sets (synthesis 590a2519, sha256 1bec5436eb414260; rows results/vasst_pysr_own_graded.jsonl, table results/vasst_final.txt)
PySR 2.7.3, 120 reference seconds (176 to 230 s on its host) against our limit of 200 s on other hosts; X and y only; + - * / exp log sqrt square sin cos, maxsize 30. Same sets, same grader, no failures. Cells: right / main / close, mean error in range, median length.
| method | raw, 90 | grouped, 60 |
|---|---|---|
| ours a331ec8 | 78 / 83 / 83, .0003, 12 | 60 / 60 / 54, .0005, 14.5 |
| ours, new defaults | 62 / 62 / 74, .0019 | 60 / 60 / 54, .0005 |
| PySR, length pick | 81 / 81 / 84, .0009, 11 | 59 / 60 / 54, .0005, 16 |
| PySR, its own pick | 65 / 65 / 68, .0281, 10 | 50 / 50 / 50, .0435, 13.5 |
| VaSST trained, best per measure | 2 / 9 / 11, .166 | 1 / 8 / 7, .075 |
| VaSST untrained, our time, best per measure | 13 / 25 / 27, .094 | 0 / 31 / 35, .009 |
- **PySR with the length pick is level with a331ec8 by counts:** raw, right only ours 6, only PySR 9; main 8 and 6. No interval: 15 repeats of six laws are not 90 independent sets. PySR is ahead on sim1 (14 to 11) and CPE (10 to 7; main 10 to 12), behind on CL (13 to 15) and sim2 (14 to 15); FCE and FTC 15 each.
- The new defaults are behind it on raw: 62 to 81 right (only ours 3, only PySR 22).
- With its own pick PySR is behind a331ec8: raw 65 to 78, grouped 50 to 60. The length pick is the auditor's rule, not what a user of PySR gets by default.
- A look at the first 60 sets was taken and reported before the rest had run (raw 36: 32 to 31; grouped 24 each); nothing was changed. The same 60 grade the same here.
- Discarded runs (host drift): the first runs of shards 1 and 2 were also graded at that look, as a check only; `right` was the same on all 60 rows of shard 1. They count nowhere.
