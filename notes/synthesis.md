# One principle for the prior and the search (branch synthesis, part 1)

**Principle.** The equation is a network of weighted sums. Given the rest of the equation, each sum is a sparse linear regression of a *working response*, and its terms are priced by shape.
At a node with value g and mu = rest + C(g):

    t = g + (y - mu) / C'(g),    w = w_y C'(g)^2,    t ~ a + sum_j b_j phi_j(x),    price = shape once + number of copies + which inputs

- mu = the current fit: a Gauss-Newton (IRLS) step, i.e. a local move. mu = the data (y itself): t = C^-1(y), i.e. "undo the operation", which needs no starting equation.
- The gain of a term is N/2 log(rss ratio) - 1/2 log N - price. It is the only criterion: for adding, swapping, stopping and signal ("found only if (N/2) log(1 + v snr^2) exceeds the price").
- A proper Bayesian model is untouched: the regression only proposes, `Model` scores.

## What was tried and what it points to
"Search miss" = the truth outscores the returned equation and was never scored.

| idea | changed | effect | cause it points to |
|---|---|---|---|
| answer at the deadline, memory plan (speed) | stopping | 31 of 31 unanswered runs answered, 16 right | exact fits (LM) are ~60% of the time; anything that needs fewer of them counts |
| 3-nat gate removed (prior-mix) | stopping | 0 of 7 at 300 s, 2 of 7 at 600 s / 12 GB; error about halved on those 7 | the gate tests one root at a time; behind it the search is too slow |
| factors x_j^a * tree, linear terms projected out (search-additive) | proposal | fair_term, unseen noise seeds: 31 -> 44 of 80, 0 lost | regression at the hole of x_j^a * g. By marginal correlation the true term ranked 160-457, given the rest it ranked 1 |
| products / ratios of up to 3 inputs; x_i * u(x_j) (core-poly) | proposal | found x16 * cos(x5) on a real set | the same regression, another context |
| pilot: fast scores linearised at the fit, not at y (search c5) | proposal | 14 of 17 with it, 10 of 17 without | working response at the current fit |
| exp top (v2) | model + proposal | laws found through it fall 44 -> 10 once b x1 is added; the others 58 -> 37 | the exp top is the *only* operation v2 undoes, and only for the whole y |
| deep move: contexts on a grid around a subtree | proposal | relativistic 0 -> 4 of 6, Planck 1-3 of 6 | enumerates blindly what a regression at that node ranks at once |
| `res` (pair products against the residual, p > 12) | proposal | needed for interactions without main effects | regression of the residual, additive context |
| logprod, flip, final image check (search c5) | proposal | +10 on its own 17 runs; new_forms 163 -> 167, fair_term 47 -> 46 | hand-made jumps between contexts; do not generalise |
| linear part as one subset; dense term; scale of b (core-linear) | prior | truths with 10+ terms no longer lose to "constant"; error / best baseline 1.34 -> 0.95 | ~9 nats per term is the shape price paid k times for one shape |
| shape once, then copies, then inputs (one-framework) | prior | contains the linear case exactly; tests running | the same statement for every shape |
| mixtures, learned and cheaper op prices (prior-mix) | prior | 52-54 against 53 of 120 | rival and truth use the same symbols: a generic price cannot separate them |
| EML lengths as prices (grammar-ablation) | prior | classic 211 -> 111 of 240 | price has to follow use as a building block, not length of a proof |
| Zellner-Siow, EB g, exact constant codes (zs-codes, noise) | likelihood | 506 -> 501-505 over nine suites; fresh draws 0 gained, 3 lost | rescoring cannot return what was never scored |
| rational snapping (noise) | reporting | SRBench strict 4 -> 11 of 18, structures unchanged | formatting |
| neural first guess (neural-init) | proposal | inside the noise of a second chain seed | the net ranks shapes from y; so does one regression, exactly |
| Rao-Blackwell masses, unseen mass, box filter | reporting | no better answer | none about the search |
| 10x sweeps, more chains (deep-search, calibration) | search | competitive inhibition 0 -> 5 of 6; Planck, relativistic 0 | barriers: the way there passes through worse states; a jump is needed |
| greedy clean-up of the answer | search | repairs 2 of 35 | the misses are other shapes, not junk on the right one |

**Pattern.** Every search change that generalised is the regression above in one more context, and it helped by *conditioning on the rest* (projecting it out) instead of guessing it.
Every change that did not help re-ranked equations already scored. The prior change that helped removes a price paid several times for one shape.
Prior and likelihood misses (78% of the misses on random draws, `rand_bench_2`) stay: the data do not pay for the true form. The principle does not promise anything there.

## First test (development data)
`peel.py`: start from y, regress, and grow the context (multiply by u(x_j)^+-1, or undo inv, sqrt, sq, exp), at most 3 operations deep; then the same for each root's residual given the other roots.
On the 78 known search misses with p <= 12 of `rand_diag`, `rand_like_diag`, `search_additive_fair_term_diag`:

| | right function | another equation above the truth | time |
|---|---|---|---|
| peel, from y alone | 39 of 78 | 6 | about 1 s, 3 runs above 5 s |

What it took, both consequences of the principle:
1. **The data are only the first pilot.** Undoing 1/g on noisy y gives weights y^4: a few points decide and useless equations looked perfect. Two more regressions linearised at the fit, scored in the units of y, repair it (17 of 78 rows done at that point: 6 right before).
2. **Condition on the rest.** With all inputs projected out, `law + b x1` is reached although the slope b is unknown.

## Predictions, and what would disprove it
1. One move replaces the factor screen, the pair screen for p > 12, the exp(c * tree) entries and probably the depth-2 library, without loss. *Disproved if* removing them after adding the move loses more than 2 right equations.
2. The gain is on nested sums (a function around a sum of 2-4 terms) and laws next to linear terms, and near zero where misses are prior / likelihood misses (rational next to linear terms, SNR 2). *Disproved if* the gain is the same everywhere: then it is just more search.
3. Given the true rest and context, the true terms are the best subset whenever the gain exceeds the price. *Disproved if* the truth outscores the result, its context was tried, and the regression ranked something else first.
4. The two halves add: a cheaper repeated shape makes g with 3 equal terms (norm in 3D) both cheaper and easier to find.

Limits: sin / cos of a sum and ln with unknown scale cannot be undone (periodic; the scale is not absorbed); they are only in the list of simple functions, on a grid. A pole inside the box breaks the data pilot.

# Part 2: the move in infer.py, and its frozen test
Frozen at f258d6a, against 39e780c. 200 unseen draws (seeds 770,000+), both versions back to back on the same host, .92 x 120 reference seconds, 3 GB, 4 hosts; nobody read a row before all 400 were in. `python frozen_report.py` gives the full table.

| group | n | right | MSE in range | MSE extrapolation | size |
|---|---|---|---|---|---|
| classic laws | 60 | 24 -> 21 (+0 -3) | .183 -> .134 | .286 -> .287 | 15.0 -> 12.8 |
| random equations | 60 | 19 -> 23 (+5 -1) | .272 -> .242 | .287 -> .256 | 35.4 -> 22.4 |
| p >= 100, N <= 200 | 60 | 37 -> 42 (+5 -0) | .142 -> .063 | .191 -> .083 | 4.9 -> 5.2 |
| nested sums | 20 | 2 -> 4 (+2 -0) | .0045 -> .0014 | .0134 -> .0058 | 16.5 -> 12.1 |
| **all** | 200 | **82 -> 90 (+12 -4)** | **.180 -> .132 (-27%, 90% interval 17-37%)** | **.230 -> .188 (-18%, 6-30%)** | 18.2 -> 13.3 |

**The marks (MSE down 5%, right not down by more than 2; p > N not worse) are met.** Absolute error: -20% in range, -13% beyond it. Median time 9 -> 17 s. Failed runs: 1 -> 0.

Against it:
- Classic laws lose 3 and gain 0; extrapolation there does not improve. Of the 4 losses in all, 2 are search misses (the old answer has the higher score: 770036 by 4.3 nats, 770026 by 1.1, where the new search stopped after 16 s against 121 s) and 2 have the higher score with the new answer (770021 by 36 nats: a junk root that fits a few points and gives extrapolation error 1; 771037 by .3).
- With p >= 100 the gain is in laws among irrelevant inputs (2 -> 4 right, MSE .40 -> .10). Linear truths are unchanged (14 of 15), pairs +1.
- infer.py 308 -> 472 lines (model.py unchanged, 116): the old screens went, the move is longer than they were.

SRBench, 54 problems, 1% noise, 600 s (measurement only; the old rows are of speed 0de6748, from another host, so not paired): strict 10 -> 14, right structure 31 -> 36 (+8 -3), mean MSE .0018 -> .0002.

For the owner (model, not search): a dispersion parameter for counts; a fit that stops at its iteration limit can give a finite score to a state that is rank-deficient in the limit.

**Rerun after a bug.** In f258d6a an equation adopted by peel after the deadline was scored without its prior (found by core-poly; the old arm has no such code). 26 of the 200 draws came near a deadline (97% of the budget, or of half of it where two noise models share it). Rerun with the fix, both arms on one host (`results/synth_frozen_redo_*.jsonl`): right 8 -> 11 (as frozen: 8 -> 10), MSE .243 -> .194. All 200 with these 26 replaced: **right 82 -> 91 (+13 -4), MSE .180 -> .132 in range, .230 -> .188 beyond**; the 174 others alone: 74 -> 80, .170 -> .122. The marks hold either way.
The budget was longer than stated: the host factor was timed with the code of 39e780c, not 7f6ec0d (1.60 instead of 1.43 on one host), equally for both arms.

## Peel fix e4542bd (improve all three starting answers; proposals on up to 1000 rows; lognormal working data): development test
110 fresh development draws (750,100+), against f258d6a, both with the deadline bug fixed (`results/synth_dev6_*.jsonl`): right 52 -> 55 (+5 -2), MSE .086 -> .068 (-20%, 90% interval 3-41%), beyond the range .178 -> .146, size 15.2 -> 12.5, mean time +15%. Many inputs: identical answers in score. Nested: right 8 -> 10, but MSE .0010 -> .0013 and .008 -> .012 beyond.
Three quarters of the drop in error come from 7 count data sets that are over-dispersed (negative binomial, fitted as Poisson); in 5 of them the new answer has the lower score, so that part is luck, not search. Without these 7: MSE .062 -> .057 (-8%), nearly all from one draw (751111). 60 long products (755,000+, before the bug fix): right 20 -> 30 (+13 -3).

# Part 3: two prior candidates for linear equations, frozen test: BOTH FAILED their marks
**Status: 54e92d5 (B) and 8081ba6 (C): TESTED, NOT ADOPTED.** Also superseded: 917d6b4, f8b04d6, aad1952, 6e17296 (earlier forms). The default model stays v2 + finiteness (A, 7c38c2b); no further round. The code on this branch is A's again; B and C remain reachable by hash.
The peel fix e4542bd (part 2) is accepted and merged on search-additive as its own commit.

`bench_final.py` (groups, seeds 761,000-768,035 and marks committed before the first run), 344 draws, 7 hosts, no row read before all were in, 0 failed runs. A = search-additive 7c38c2b; B = A + every input at once as one extra state (54e92d5, same run as A); C = B + a size prior for the linear part of every equation (8081ba6, own run). Full tables: `results/final_report.txt`.

| mark, against A | B | C |
|---|---|---|
| 1 many + dense: MSE -10% | -19% pass | -21% pass |
| 2 few: MSE +2% at most, right -1 | +.7%, 35 -> 34 pass | -27%, 35 -> 37 pass |
| 3 near (non-linear, almost linear): +2%, right -1 | **+4.1%**, 28 -> 28 fail | **+14.7%**, 28 -> 28 fail |
| 4 classic: +2%, right -1 | -.1%, 17 -> 17 pass | **+5.5%**, 17 -> 17 fail |
| 5 random + wide: +2%, right -2 | 0%, 45 -> 44 pass | **+8.6%**, 45 -> 44 fail |
| 6 mixed: +2%, right -1 | -14%, 13 -> 13 pass | -65%, **13 -> 11** fail |
| all 344 (no mark) | right 138 -> 152, MSE -14% | right 138 -> 154, MSE -17% |

What decided it (read after the verdict; it does not change it):
- **B fails on one draw of 48** (764040, one input): there "every input at once" and the equation with x1 are the same equation, scored twice, and the shrunken copy won by 1 nat. The group's error is tiny (.0003), so one draw moves it by 4%. This is a flaw of the candidate, not of the test: one equation has to have one score. Its real cost elsewhere: with 5 linear terms + one non-linear one, the all-inputs answer replaced better equations (MSE .019 -> .025).
- 766011 counts as lost only by my scoring rule (outside the linear groups an all-inputs answer never counts as right): the truth is linear in all 3 inputs, and the answer was the all-inputs state.
- **C fails broadly**: cheaper plain terms replace a non-linear root by a line where both fit (ln x -> x: 764003, 764027, 765034) which fails marks 3 and 4. The rise in the random group (mark 5) comes from over-dispersed counts fitted as Poisson (three draws: 766005, 766018, 766020), where scores mean little. Mark 6 fails on two lost equations (768018, 768022). It gains where terms are many: few +2 right, 10 linear terms + one root MSE .175 -> .039.
- **p > N, linear (70 draws): B changes nothing, C -5.5%.** The gain on dense truths is entirely at p <= N (16 of 21 right there, 0 of 11 at p > N).
