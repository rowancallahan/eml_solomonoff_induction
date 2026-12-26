# The method on one page
**The object.** An equation is a network of one kind of node, eml(x, y) = exp(x) - ln(y), with the inputs and 1 at the bottom. Sums, products, sine and numbers can all be written with it.

**The dictionary.** Nobody reads such networks, so useful pieces get a name: +, *, exp, ln, square, sine .. Each name has a price in bits. The prices are ours; they say what we expect to meet. You can change them in one table (`prior=dict(..)`).

**The prior.** Probability of an equation before the data = 2^-(its length in bits). Long equations are unlikely. All these probabilities together sum to at most 1 (proved for equations without repeated parts; with them not proved, no violation known).

**The posterior.** Probability after the data = prior x evidence / (the same summed over all equations). Evidence = how well the equation predicts y when its coefficients, intercept and noise level are averaged over instead of tuned. This is where Bayes punishes needless terms.

**What the program does.** It cannot score all equations, so it searches for good ones and shares the probability among those it has scored. Hence

    fast answer = exact posterior + two errors:  (1) equations never scored,  (2) evidence computed by a formula that is exact for linear terms only.

Among all statements that use only the scored equations, this one is the closest to the exact posterior (proved).

**How good is it?** On eight small problems we listed every equation and computed the exact posterior. "Share" is the probability of the program's best equation.

| problem | program's best equation | exact best the same? | share stated | exact share | never scored |
|---|---|---|---|---|---|
| 1 weak signal | no term | yes | .84 | .84 | .01 |
| 2 product of two inputs | x1 + x2 | yes | .76 | .75 | .02 |
| 3 exp output | exp(x1 + x2) | **no**: exp(x1 + x2^2) | .55 | .41 | .07 |
| 4 exp output, ten inputs | exp(x1 + e^x2) | yes | .65 | .97 | .00 |
| 5 linear, ten inputs | x1 + x2 | yes | .63 | .61 | .03 |
| 6 saturation | ln x | yes | .74 | .74 | .03 |
| 7 sine with a free frequency | sin(c x) | yes | .87 | .39 | .15 |
| 8 exponential decay | exp(x) | yes | .97 | .94 | .03 |

(Coefficients left out. In problems 1, 2, 4, 5 and 6 the exact best is not the true equation either: the data do not settle it.) The large gaps, 3, 4 and 7, come from exp outputs and constants inside a term: there the evidence rests on one more choice of prior.

**Guaranteed:** the prior is valid (its sum: proved without repeated parts only); the shares are the best possible on the scored equations; for a GIVEN linear equation with normal noise its probability intervals are exact under our prior.
**Not guaranteed:** that the best equation was found; that a stated share is right when constants or an exp output are involved; that intervals hold after the equation was chosen on the same data (95% intervals held in 88-94% of cases, and in 78-84% on data that break our assumptions).

**The true sampler** (sampler.py, sampler_free.py) has no such gaps in principle: its visited shares move towards the exact posterior, whatever the start. The price is time and small problems. See "The true sampler" in notes/true_sampler.md.

# The theory in full (part A)

**In short.** One network of exp(x) - ln(y) nodes; a dictionary of named pieces, each with a price chosen by us; prior = 2^-(length); numbers integrated out. The posterior is exact in principle. We compute it on the equations we find: the best possible answer on that set (theorem), an approximation of the whole with two measurable errors, missing equations and approximate evidence. Exact today, given an equation: its evidence and its credible intervals, if the output is linear, the noise normal and no constant is free; everything else is approximate. The prices are ours: some disagree with published formulas (+, * and / are cheaper with us). The last section lists every term of the code with its place in the theory.

Labels: **[T]** theorem, **[A]** approximation, **[C]** choice. Numbers: `python check_theory.py` (8 s), or counted on the 1,291 reported equations of the stored grid (without the suite `real`).

## One network, one prior
**There is one object: a network whose every node is eml(x, y) = exp(x) - ln(y), with the inputs and 1 at the bottom.** A prior on such networks, and Bayes' rule, are the whole model:

    p(network | y) = 2^-L(network) p(y | network) / p(y),      L = code length in bits.

Numbers, sine, products, terms and coefficients are not further ingredients. They are parts of this network that we COLLAPSE, because nobody wants to search inside them:

| collapse | what happens | status |
|---|---|---|
| **macros**: exp, ln, +, *, /, square, sin .. | a named subnetwork becomes one symbol with one price | **[T]** each is an eml network (proofs in lean/, sin and cos through complex numbers and outside isolated points; table below). **[T]** a prior on the short names gives a prior on networks: write every name out and add up the shares; the sum stays at most 1. **[C]** the price of a name |
| **numbers**: a, b_k, constants inside a term | a subnetwork without inputs is a number; instead of listing them we integrate over a density | **[T]** these numbers include all fractions, so they come as close as one likes to any real number; and for any density there are priors on fractions whose evidence tends to the integral (the evidence is continuous and bounded). **[C]** which density: g-prior, 1/2 log N |
| **the top**: a + sum of b_k term_k, or exp of it | sums and products of the network's last levels, a and b_k integrated out; the exp output is one more node, eml(., 1) | **[T]** closed form for normal noise; **[A]** exp output and constants inside |
| **equal functions** | networks that compute the same function are one hypothesis | **[T]** they have the same evidence, so the posterior of the function is the sum over all of them. **[A]** today: the shortest one only, a lower bound |

eml nodes / depth behind the names: exp 1/1, ln 3/3, minus 5/4, negative 8/6, 1/x 8/6, product 8/8, ratio 8/6, sum 13/8, square 8/8, cube 16/16, root 25/15 (value, nodes and depth checked in check_theory.py), sin 183/42, cos 142/48 (sizes from the Lean table). Shorter networks may exist.

**The dictionary is the prior knowledge.** A symbol of physics (sine, root, product) is a pattern that people found important enough to name. Giving it one word says: expect it more often. In Solomonoff's terms this is the choice of the reference language.
- **[T] Invariance.** With another dictionary the length of an equation changes by at most a fixed amount per word used (the length of that word written in the other language). So with growing N, where the evidence grows like N, the choice is overruled for equations that fit differently. For equations that fit equally well, and for small N, it is not: the bound is hundreds of bits for sine, and there the prices decide.
- **Do our prices look like published formulas?** The Bayesian machine scientist (Guimera et al., Science Advances 6, 2020, eaav6971) fitted one cost per operator to 4,080 expressions from Wikipedia. Values as stored in the package autora-theorist-bms 1.0.6 ("Guimera2020"), nats turned into bits; the paper's own table was not read. They are costs in a maximum-entropy model, not frequencies, and the level depends on how their trees are counted, so only the ORDER can be compared. Nothing was refitted.

| | square | negative | ln | root | exp | * | cos | + | / | sin | cube |
|---|---|---|---|---|---|---|---|---|---|---|---|
| published formulas (BMS), bits | 4.8 | 4.8 | 6.8 | 6.9 | 6.9 | 7.2 | 7.9 | 8.4 | 8.5 | 8.6 | 8.6 |
| ours, bits | 4.6 | 6.1 | 4.1 | 5.1 | 4.1 | 4.1 | 5.6 | 4.1 | 4.6 | 5.6 | 6.1 |

  Rank correlation 0.22; without "negative" (we make it dear because the sign of b_k already covers it) 0.51. So the order agrees only in part: square is cheap and cube and sine are dear in both, but we make +, * and / much cheaper than they do. In our model a sum of terms and the powers in it are mostly built by the top, so + inside a term is not the same event as + in their trees.

**What this does not give.** The price of a name does NOT follow from its network. We tried: with every macro priced by its true eml size, 111 instead of 211 of 240 classic laws were found (grammar-ablation notes; sine then costs hundreds of bits). So the prices are choices about which parts of the network we expect to meet, and they belong in the user's table. Seen this way, `bits` is the price of a collapsed piece and `nest` the price of every piece that is not at the top of its term, i.e. of depth in the collapsed network.
**Same as today:** all scores and answers. This section only says what they are.

## Prior, evidence, inference
1. **Prior.** p(G) = 2^-L(G) on collapsed networks G: a set of trees over the names, L from the user's table.
2. **Evidence.** p(y | G): a, b_k and the noise integrated out (g-prior, g = N).
3. **Answer.** The equation reported has the smallest L(G) - log2 p(y | G): the shortest total description.
4. **Inference.** Score a set S of equations; give each its share within S. **[T]** Among all distributions q on S this one is closest to the posterior in KL(q || p), and
   KL = -log p(S | y) = the missing mass on a log scale,  log sum_S p(y, G) = log p(y) - KL.
   Proof: for q on S, KL(q || p) = KL(q || p(. | S, y)) - log p(S | y), and the first term is 0 only at the renormalised posterior.
   So a new equation only raises the bound. Peel, chains and polish only choose S; none can make the answer invalid. **Our method is the variational case with point masses; a sampler is the case where S is visited at random.** How large the missing mass is, this theory does not say.

## Does the prior sum to at most 1?
- **[T] For any prices.** If the shares 2^-price of the symbols at one node sum to at most 1, so do all trees: with m_d the sum over trees of depth d, m_0 = 0 and m_(d+1) = phi(m_d) <= phi(1) <= 1. K roots with share 2^-(K+1) then also sum to at most 1.
- **Limit of the proof (found by theory-check, part4a.md).** It covers ORDERED equations, with or without pointers. The program instead takes K! times the price of ONE order, the sorted one. Without repeated parts all orders cost the same, so nothing changes. When terms share a part (pointers across terms) the orders have different prices, and K! times the sorted one can exceed the true sum over the orders: up to 1.5 times (.4 nats) in a sample of pairs; that is the largest seen, not a bound. So for the program's prior with repeated parts "at most 1" is NOT proved. No violation was found, nor searched for. The shares on the scored equations are not affected as shares; the prior odds of such equations are off by this factor. Exact repair: sum over the orders.
- Today: symbols sum to exactly 1. Trees sum to **.35** without pointers, at most **.92** with them (1.024 children per node: some trees never end). Less than 1 is allowed (Solomonoff's prior does the same) and cancels in the posterior. **Hidden choice:** each extra root pays for the gap, .66 bits at w = .5 beyond the printed prices (1.04 at .3, .36 at .7; 1.5 for the grammar alone). Normalised, the default prior says stop = .68, not .5, and 79% plain inputs, not 50%. No new entry is needed: `stop` and `w` already move these, and check_theory.py prints them for any w.
- **[T] w.** Today's rule equals the true mixture v * "a plain input" + (1 - v) * grammar with v = (w - W0) / (1 - W0). Default w = .5 is v = .435, not .5.
- Not claimed: Solomonoff's optimality. Our language has no loops, so it is not universal; and we take the shortest form of a function, not the sum over all its forms [C].

## Rules that do not follow from the theory
| rule | status | proposal | effect |
|---|---|---|---|
| repeated trees: division by c! | **was an error [T]**: the c! equal modes of the constants cancel it | **repaired** | + ln c!; 0 of 1,291 equations; 0 of 560 answers change |
| start limit 1e12, none at the end | not needed [T]: the evidence does not change under a + b t | delete in the score, keep "finite" | 49 equations in 20 of 560 sets were refused; without the limit no answer changes. The limit at the end too: 1 answer, worse |
| a pointer also counts unfinished parts | can't be decoded in order; still sums to <= 1 | count finished parts (one line moves) | at most 1.1 nats, 53 equations; 0 of 560 answers |
| the constant counted twice: no term, linear output, and no term, exp output | the same function: a duplicate in the implementation | leave out the second. **Not done: the code still scores and counts both (4/5 and 1/5)** | 17% of the found probability in reference case 1, where no term is the answer |
| K! times the price of the sorted order | [A] of the sum over orders; can be too high, then "sum at most 1" is not proved | keep, state it | within 1 nat, 48 equations share parts; 0 of 560 answers |
| pointers between roots | [C] | keep: pointers inside one tree only would cost up to 17 nats | 48 equations |
| finite on the box | part of the prior, given X; [A] at fitted constants | keep, say so | without it 5 of 560 answers change, 2 worse, 0 better |
| intercept test | a second question about the reported equation [C] | keep outside | score error between -.69 and ln(1 + N)/2 - .69 nats [T]; put into the score, 1 : 1, 45 of 560 answers change: 4 better, 10 worse, 31 equal. **Kept outside: a stated deviation from the theory** |
| free constants: 1/2 log N | [A] exact only for the linearised model, prior centred at the fit | keep, state the error | **-2.1 to +.8 nats** on 10 cases, no better with less noise (check_theory.py integrates over 9 standard deviations only and shows -1.5; ln(x + c) has a longer tail) |
| exp output, normal noise; Poisson | [C] formula of the linear case, or BIC | keep, say so | exp output: integral right to .15 nats, the prior is the choice (case 4 below); Poisson not measured |
| 4/5 : 1/5, 2^-(K+1), prices, w, g = N | [C] | move to the user's table | none |
| noise family with the largest sum | [C] | keep; show both shares. The families have improper priors on different scales, so their ratio is a convention | shortest equation instead of the sum: 1 of 560 answers |
| linear_only, "many small effects" | two other priors, not cases of this one (linear_only sums to 1) | keep apart, name them so | none |

## The user's prior, in one place
One table in model.py (`PRIOR`, class `Prior`); pass only what you change, the rest keeps today's value:

    fast(X, y, prior=dict(w=.3, exp_output=.1, stop=.5, free=3/4, rational=1/4, bits=dict(sin=8, mul=4.2)))

`bits` are full lengths; nothing is added behind the user's back (before, 2.12 bits per symbol were). x and pointer add log2 of the number of candidates. Checked at the start by assert: every length positive and finite; symbols sum to <= 1; free + rational <= 1; every share strictly between 0 and 1; no unknown entry. A table that passes is a valid prior, by the theorem above (limit: repeated parts across terms); one that fails stops and prints its sum. - **`plain`, `ends`** replace `w`, `stop` by what they mean once the prior sums to 1: today is plain = .79, ends = .68 (P(no further term)). plain = .5 gives half plain inputs (w = .21). `ends` has a floor, .58 at plain = .5: below it an extra term would need a negative price, and the proof that the prior sums to at most 1 would fail. Pointers and merged forms are left out of this conversion [A].
- **`nest`** (default 0): extra bits for every operator, or pointer to one, inside another operator of the same term. c * and c + are looked through, the exp output does not count. sin(ln x) pays once, ln x + sin x nothing, x1 * x2 * x3 once. A pointer pays, so writing the inner part once as its own term does not avoid the price. **[T]** valid for every nest >= 0: the shares at a node inside an operator only fall, so phi(1) <= 1 still holds at every depth. The search's own ranking (peel) does not know this price; the exact score does.

Making one symbol cheaper therefore means making others dearer. Not covered: `linear_only` has its own prior and ignores the table.

**What a reader needs to recompute a prior** (gaps found by the independent check, branch theory-check)
- Full lengths in bits: x 3.12, 1 4.12, pointer 3.12, eml 3.12, add 4.12, mul 4.12, sub 4.62, div 4.62, sq 4.62, inv 5.12, sqrt 5.12, cube 6.12, exp 4.12, ln 4.12, sin 5.62, cos 5.62, neg 6.12, sc 4.12, sh 4.12. x adds log2 p; pointer adds log2 of the number of parts seen so far. A free constant costs its operator (sc or sh, see `BITS` and `bits` in model.py) + 0.42; a fraction m/n + 2.09 + 1 + 2 log2(|m| + 1) + 2 log2 n.
- A pointer goes only to a part WITHOUT a free constant, and only such parts are counted.
- The exp output is PROPOSED only if more than half of y is positive (infer.py). The prior does not have this rule: it belongs to error (a), equations never scored.
- Missed optima: in the check 6% of the equations with constants scored more than 1 nat below its own optimum, a lower limit.

## Known faults of the current version
Not repaired: the owner has set the current version. For a later one. Reproduced by `python known_faults.py`.
1. **Negative mean.** Poisson and lognormal data, linear output: the optimiser may end at a negative mean; the residual is then replaced by a huge number and the equation gets probability 0. Wrong, since a valid fit always exists (all b = 0, a = mean of y). Error (b), without a bound. Found by the independent check (branch theory-check): 34 of 7,452 equations without constants, 32 of them Poisson. Effect on reported answers not measured. Likely repair: when the mean turns negative, shorten the step or start again from the constant fit. It changes `Model.fit`, so all Poisson and lognormal sets must be run again.
2. **A constant counted twice.** "No term" with linear output and with exp output are the same function (if the mean of y is positive); both are scored and counted, with prior 4/5 and 1/5. Too much share for "no term": 17% of the found probability in reference case 1. Repair: leave out the second.
3. **One function in a longer form.** A term is replaced by a cheaper equal one only if that one is in the library of the current search stage (`infer.Model.state`). Before a library exists, or when the short form is not in it, the longer form is scored at its higher price, e.g. ln(sqrt(x)) for ln(x): 3.5 nats, seen in reference case 1; its share is then too small. Repair: always compare with the shortest known form, in every stage.

4. **An equation with a constant refused from a flat corner.** All 4 starts of a constant may end where it is nearly 0, e.g. exp(c x) becomes a line and equals a + b x; the rank rule then refuses each fit and the equation gets probability 0, though another start gives a valid fit. So a missed optimum can remove an equation, not only lower its evidence: error (b), without a bound. Found by theory-check: 211 of 5,184 equations with constants (4%); none within 3 nats of the best equation, no reported answer moved in its sets. In my own data (one input, a + b exp(c x), 300 sets per noise model) 1 of 300 with lognormal noise, 0 of 300 with normal; it was worse than the empty equation. Repair: more starts when all of them are refused.

## Fast = exact + two errors
Our method approximates the exact posterior on a stated space (all equations of the language up to a stated length). It makes two errors and no others:
(a) it scores only a set S; the rest has probability m (the missing mass);
(b) its score is off by at most e nats on S. Two sources: the evidence (Laplace, missed optima, the prior on free constants; none for linear terms), and the price, when an equation was scored in a longer form than its shortest one, e.g. ln(sqrt(x)) for ln(x) (3.5 nats, seen in reference case 1).
Stated share: s(G) = p(G) L^(G) / sum over S. True probability: P(G).
- **[T]** (1 - m) exp(-2e) s(G) <= P(G) <= (1 - m) exp(2e) s(G) for every G in S.
  Proof (p L stands for prior times evidence): P(G) = p(G) L(G) / Z and sum_S p L = (1 - m) Z, so P(G) / s(G) = (1 - m) * [L(G) / L^(G)] * [sum_S p L^ / sum_S p L]; each bracket lies between exp(-e) and exp(e).
- **[T] Sharper, per equation.** With its own error e_G for every G of S: P(G) = (1 - m) s(G) exp(-e_G) / sum_S s exp(-e). A shift common to all errors cancels, so 2e may be replaced by d = largest minus smallest e_G. And S may be replaced by any part A of it, e.g. the equations that hold 95% of the stated share; then s is taken within A and m is everything outside A.
- **[T]** Odds between two equations of S are off by at most a factor exp(2e).
- **[T] When the reported equation is certainly the best of the whole space:** its lead over the second of S is more than 2e nats, and (1 - m) exp(-2e) s > m. (No equation outside S has more than m.)
- e and m are known only where a reference is computed. In general we can say: true probability <= exp(2e) times the stated share, and not how much less.
- Known so far on toy cases, from two samplers that failed their own precision marks (notes/final_stage.md on branch synthesis): best equation unchanged, stated shares up to 2.7 times too high.

**Case 7, the largest gap (sin(c x), stated .87, exact .39; gap.py 7).** Same best equation in both.
| step | share of the best |
|---|---|
| fast answer, scored equations of the space | .866 |
| + the 26,718 equations never scored, at today's score | .844 |
| + accurate integral, same prior (Laplace error) | .849 |
| + Cauchy prior on the free constant = exact | **.390** |
Nearly all of it is the PRICE OF THE CONSTANT, 2.74 nats: today's formula places the prior of c around the fitted value, the reference spreads it over 5 units of 1 / range(x). It is a choice of prior, not a fault of the search; with scale 1 or 25 the share is .20 or .22.
The missing equations matter only after this change: .025 of the probability at today's scores, .148 at exact ones (on the scored equations alone the exact share is .457). The largest: ln x + cos(ln x) + x (.016), x^2 + 1/x + x (.016), sqrt x + sin(sqrt x) + x (.012), x^(1/4) + sqrt x + x (.010); the first twelve hold .082 together. All their terms are in the search's pool. They were not scored because the search follows good scores: each lies 5.9 to 7.9 nats behind the best at today's score, and usually none of the equations with one term less had been scored either, so no step led there.

**Case 4, exp output, today 49 nats below the reference (exp_power.py).** Both judge y itself, against the same equation without terms, so the scale is not the reason. Split for exp(e^x2 + x1) and, for comparison, case 3 (x2^2 + x1) and case 8 (x1):
| | reference - today | penalty of the signal | volume of the prior | rest |
|---|---|---|---|---|
| case 4 | +49.3 | +56.3 | -3.8 | -3.2 |
| case 3 | +2.7 | +3.6 | -.3 | -.6 |
| case 8 | +.1 | +.1 | +.1 | -.2 |
With today's prior kept, an accurate integral moves these scores by only .02 to .15 nats (evidence.py): **Laplace is not the problem, the prior is.** Today the signal is charged (tss - rss) / (1 + N) in the sum of squares. The reference charges exp(2a) b'Z'Zb / N, with exp(a) the level at the centre of the terms. For a steep exp that level is far below the spread of y, so almost nothing is charged.
Consequence for reading the reference: it lifts this charge for exp output only, not for linear output. That is one possible prior, not the truth; at low noise it favours exp output over linear.
**Can today's formula cost right answers?** Expected scores of known truths against the best linear-output rival we could construct (up to 25 terms; noise 1, 3, 10%; 60 and 300 rows; the rival's gain from fitting noise is left out; the rival search is not exhaustive, so leads are upper limits):
| truth | today's lead of the truth, nats | the same with a prior on g |
|---|---|---|
| exp(x1 - x2^2) | 49 to 315 | 69 to 813 |
| exp(.5 x1 - .5 x2), exp(.5 x1 - .4 x2^2), exp(.3 x1 + .3 x2 - .3 x3) | 20 to 142 | 33 to 527 |
| exp(.2 x1 + .2 x2) | 9 to 37 | 21 to 132 |
| exp(.05 x1 + .05 x2), nearly linear, 60 rows | **-.6 to -.1** | .7 to 47 |
| the same, 300 rows | 8 to 24 | 11 to 116 |
So: no, except where the exp is nearly linear and rows are few. The reference's prior does not help there (-.8 to -.5). What costs power is the cap of g = N, for linear and exp output alike: once rss / tss is below 1 / N, a better fit is hardly rewarded. A prior on g removes the cap, but on the 560 sets it won 7 and lost 8 right answers. This is no reason of its own for the 50 new laws: none of them has a true exp output.

**The reference (part B, new aim).** Exact on a finite space, any run time, small problems: every equation enumerated, every integral by quadrature or importance sampling with its error stated; then a sampler with the convergence proof below on a larger space. Where today's score has no proper model, the reference uses the smallest addition:
- exp output: m = exp(a) has the flat prior that the intercept has in the linear case, the coefficients the g-prior of the model linearised at b = 0 (sd ~ sigma / m). No new number. For calibration m is drawn from 0 to 200 sigma.
- free constants: a Cauchy density of scale 5, in units of the range (c * t) or size (c + t) of what they act on. One new number [C].

## Equation and background (option, off by default)
y = a + sum_k b_k term_k + sum_j u_j z_j + noise; z_j the standardised inputs, all p of them, u_j ~ N(0, sigma^2 t / p).
Integrating u out leaves today's model with noise covariance sigma^2 V, V = 1 + (t / p) Z Z' **[T]**. With H = V^(-1/2):  p(y | G, t) = |H| p(Hy | HG), the bracket being today's evidence. H 1 = 1, so the intercept stays.
Prior: t = 0 with probability 1/2, else uniform on 8 values from .1 to 300 **[C]**. Posterior over (equation, t): p(G, t | y) ~ 2^-L(G) p(t) p(y | G, t), summed over the pairs scored; t = 0 gives today's scores (with the prior on g, which the option needs). Prediction adds the posterior mean of the background given the best pair.
The background is not a term of the equation: "right terms" are read from the equation alone.

## Plan and marks (fixed now, nothing run)
1. Table and asserts, no other change. Mark: the scores of 300 stored graphs equal to 1e-9; 12 full fits without a time limit give the same equation and constants; 5 invalid tables stop.
2. Optional changes; the default is to keep what we do. Arms on the same 112 sets (every fifth seed of each block): the start limit deleted alone; start limit and pointer together (the c! repair is in every arm but the base, which is final-v3-fix). Mark, against today's version, same host, 120 s: right terms at most 2 sets fewer; median ratio of squared errors at most 1.02; mean of the squared errors capped at 1 at most .01 worse, paired. Every changed answer with a column above 1e6 is listed with its error; more spikes or worse large misses: the limit stays, or moves to the END constants as a stated part of the prior. If a mark fails, only step 1 stays and the repairs are listed as known deviations.
3. Sensitivity, no mark: operator prices +1 and -1 bit, w = .3 and .7, same sets. Since the symbols already sum to 1, -1 bit alone is not a valid code; both changes are renormalised, which leaves operators .37 dearer and inputs .63 cheaper (+1), or operators .22 cheaper and inputs .78 dearer (-1).

4. Nesting, a proposal of the owner ("k separate terms before one term that nests the same k pieces"): nest = 0, 2, 12 (then 1, 4) on the same 112 sets with the marks of step 2, and on open nested laws, which must pay for it: every third of the 360 laws 850000-850359, and the classic formulas (seed 0, both noise levels). Adoption would need a new sealed test. The smallest nest (bits) at which the separate form is the cheaper one:

| separate v nested | 10 inputs, 200 rows | 10 inputs, 2000 rows | 100 inputs, 200 rows | 100 inputs, 2000 rows |
|---|---|---|---|---|
| x1 + x2 + x3 v x1 * x2 * x3 | 0.0 | 0.0 | 0.0 | 0.0 |
| sin x1 + ln x1 v sin(ln x1) | 11.1 | 12.7 | 14.4 | 16.1 |
| sin x1 + ln x2 v sin x1 * ln x2 | 0.3 | 1.1 | 0.3 | 1.1 |
| sin x1 + ln x2 + exp x3 v their product | 0.1 | 0.9 | 0.1 | 0.9 |
| x1 x2 + x3 v x1 x2 x3 | 0.0 | 0.0 | 0.0 | 0.0 |

   Re-ranking the stored equations of the 560 sets (no new search): nest 1, 2, 4, 12 change 5, 8, 16, 24 answers; better : worse 1 : 0, 3 : 0, 6 : 0, 10 : 1; right terms won : lost 1 : 0, 1 : 0, 2 : 0, 4 : 0. This is a one-sided test: hardly any truth here is nested, so a price on nesting cannot lose. What it costs on nested laws needs the paired run (on hold).
   So today (nest = 0) plain inputs already come first, products of symbolic pieces are close, and nest = 2 puts the separate form first in every pair but one. The exception is a composition of one input, sin(ln x1): it names the input once, the separate form twice, and it saves a coefficient. That takes 11 to 16 bits; nest = 12 does it with 10 inputs and 200 rows only.
5. Prior on g: arm hyper, same sets, marks of step 2.

**Two tests by ranking the stored equations again (no new fits); marks fixed before any look.**
(a) accurate evidence for the leaders: every found equation within 8 nats of the best with exp output or free constants gets an integral instead of today's formula; prior of the constants: unit information around the fit (it depends on the data, so it is not a proper prior in advance). (b) the same with Cauchy(0, 5) and (0, 25). More than 2 terms or constants: importance sampling around the fit, tested against the grid first; error above .1 nats: the equation keeps today's score and is counted.
Marks for each, on all 560 open sets: right terms won - lost >= 0; mean of the squared errors capped at 1 at most .002 worse, paired; extra time at most 5 s (median) and 20 s (any set). (b) also: truths with a free constant, right terms lost - won at most 2. Fewer than 5 changed answers: "no measurable effect". **These are no-harm marks: met means "not worse, and nearer to the theory", never "better".**
**Result: both tests FAILED their marks; today's score stays.** 559 sets (one has no finite equation), 236 of them with an equation to score again, 5,409 equations (rerank.py; every changed answer in results/true_sampler/rerank.txt).
| | (a) accurate, today's prior | (b) Cauchy 5 | (b) Cauchy 25 | mark |
|---|---|---|---|---|
| changed answers | 5 | 13 | 14 | at least 5 |
| right terms won : lost | **0 : 3** | **0 : 1** | **1 : 2** | won - lost >= 0 |
| squared error, mean change (error) | .0000 | +.0010 (.0009) | +.0010 (.0009) | at most +.002, met |
| truths with a free constant, right answers lost - won | - | 1 | 2 | at most 2, met |
| extra time, median / largest, s | 0 / **77** | 0 / **180** | 0 / **47** | 5 / 20 |
| change of a score, nats: 5%, median, 95% | -.7, .0, +.1 | -3.9, -1.3, +.3 | -5.1, -2.2, +1.0 | |
| error above .1 nats, today's score kept | 364 | 147 | 176 | |

- (a) The Laplace formula is good: the median correction is .00. The three lost answers each took a term with a free constant in place of a plain one (sin(c x) for x^3, ln(c + x) for ln x, exp(c x) for x^2).
- (b) The dearer constant removes needless ones (x1 (c + x2) becomes x1 x2 + x1, the same function: 5 sets) but also true ones: in 820281 a true cosine was lost and the error rose from .0003 to .52.
- The numbers are small: 1 to 3 answers of 559 are not a proof that the accurate versions are worse. They give no reason to change, and the marks say so.
- So the exact reference and practice part here: case 7 shows that the stated share of an equation with a free constant can be more than twice too high. **Say so in the output, do not change the score.**
Prepared, not started (the owner decides on new fits): laws_targeted.json, all 50 of the 360 opened laws 850000-850359 with a constant inside a term. They can test the constants only: every one of these laws is a formula plus b x1, so none has a true exp output.

## What the output says (post.py; search, score and equation unchanged)
- **Given the equation. [T]** Linear output, normal noise, no free constant: integrating sigma out of the g-prior posterior gives for the coefficients a Student t with nu = N - 1 degrees of freedom,
  centre q b^, scale^2 = q S / nu * diag (Z'Z)^-1,  q = g / (1 + g), g = N,  S = rss + (tss - rss) / (1 + g),  Z centred.
  Intercept: scale^2 = S / nu * (1 / N + q z'(Z'Z)^-1 z), z = column means. Equation without intercept: nu = N, nothing centred. Same for ln y with exp output. Checked against 400,000 draws of the model.
- **[A]** Free constants, exp output, other scales: the same formula for the model linearised at the fit. Good for sin(c x) (95% intervals hold 94.5-95.2%), about twice too wide for b exp(c x), where b and c are almost interchangeable.
- **Coverage [T].** If the coefficients are drawn from the g-prior, coverage is exact (4,000 data sets: 95.0-95.8%). For FIXED coefficients it is not: S contains (tss - rss) / (1 + N), which does not fall with the noise. The intervals get too wide when the noise is low: at N = 40 by 1.10, 1.86 and 5.4 times for noise .3, .1 and .03 of the signal. With a flat prior on the coefficients of the given equation (S = rss, nu = N - fitted numbers) coverage is exact for every truth. **Proposal:** keep g = N to choose the equation, print the flat-prior interval. It is a second prior, a choice [C]; the coverage run shows both.
- **Over the found equations.** Shares p(G) / sum over S; share of a term or input = sum over the equations that hold it; its interval = the mixture of the t's, given that the term is in. All "among the equations found". The averages use equations with intercept.

- **One prior for both, the purer way (`g="hyper"`).** Give g itself a prior, 1 / (2 N) (1 + g / N)^-1.5 (hyper-g/n of Liang, Paulo, Molina, Clyde, Berger, JASA 2008; their theorems not read here), and integrate it out: one integral per score, for the choice of equations and for the intervals. Why it repairs the width: at low noise the posterior of g settles where g rss / tss = (N - 1 - K) / K, so S / (N - 1) = rss / (N - 1 - K), the classical variance [A, derived at the mode]. Checked: coverage of the 95% interval 93-96%, width 1.00 to 1.01 of the classical one at noise 1 to .03. Its effect on the choice of equations is an arm of step 2.

**Coverage run: marks, fixed before it.** (Added before the run: "hyper" has the same marks as the flat interval.) Data: the 560 open sets, scored equations of the stored run; no fresh seeds. Errors are between sets.
- (a) true equation given, block test1 (normal noise): flat-prior intervals within .03 or 2.6 errors of 80% and 95%. g-prior: not below that; its width is reported.
- (b) reported equation, right terms, test1: not more than .05 (or 2.6 errors) below 80% and 95%.
- (c) all reported equations: no mark, reported. Same for the blocks breadth (three quarters of it is not normal noise) and dense (many small effects, not our model).
- Term shares, test1, in the bins .01, .2, .5, .8, .95, .99, 1: hit rate within .05 or 2.6 errors of the mean stated share.
**Result (notes/coverage.md).** All interval marks met. **Three of six marks on term shares failed**, the bins below .8: stated .04, .34, .67, true .21, .56, .84. Not recalibrated; the output says so.
**Decided:** g = N for everything, for the choice and for the intervals; no prior on g (re-ranked: 49 answers change, 13 better, 12 worse, right terms won 7, lost 8), no flat interval. The averaged interval is printed beside the one given the equation (post.text, printed by `bench_unified.py data`).

## Guarantees
1. **Bound [T].** log sum_S p(y, G) never falls as S grows; its distance to log p(y) is the KL of our answer and the log of the missing mass.
2. **A sampler converges [T], but the theorem gives no useful time.** Space: countable, prior p normalised, Z = sum p(G) L(G), L the evidence relative to the empty equation.
   L <= M = (1 + N)^((N - 1) / 2), because the formula of today is largest at rss = 0, for free constants and exp output too. The reference has no such bound for exp output (case 4 exceeds it): there the chain still converges, without a proved speed.
   Let every move keep the posterior pi, and let a share eps of the steps propose from p. From x to y such a step has probability eps p(y) min(1, L(y) / L(x)) >= eps p(y) L(y) / M = eps (Z / M) pi(y). So from any start, after n steps, total variation <= (1 - eps Z / M)^n -> 0.
   In numbers: Z / M is about 10^-29 in a case with 40 rows. It proves convergence, not that any run is long enough. (Mengersen and Tweedie, Ann. Stat. 24, 1996, 101-121, treat the general case; their text could not be opened here, the proof above does not need it.)
3. **Not guaranteed.** That the reported equation is the best one. Finding the sparsest linear fit within a given error is NP-hard (Natarajan, SIAM J. Comput. 24, 1995, 227-234; abstract read). Today's search can stop without ever scoring some equations, so theorem 2 does not apply to it: its answer has no limit guarantee.
4. **Certificate per answer (certificate.py).** No single addition, deletion or swap over the inputs, all u(x_j), all x_i x_j and x_i / x_j raises the exact score. [T] for linear output without free constants (prices without pointers); otherwise the 40 best neighbours are scored exactly, which can find a gain but not exclude one. It says "local optimum", not "best".
   **On the 560 open sets:** 11 equations can be improved by one step (5 of the 74 runs stopped by the clock at 110 s, 6 of the other 486), by .01 to 8.6 nats; 549 cannot. All 11 are among the 506 linear ones, where the check is a proof; for the 54 others it only found nothing. Time: median .15 s (.7% of the run), 95% below 8.3 s, largest 69 s.
   Repeated until no step gains (1 to 13 steps, up to 86 nats): squared error in range lower in 6 sets, higher in 4, equal in 1 (mean .190 -> .186); right terms 6 -> 5 (won 1, lost 2); one more false term in 5 sets. The clear gains (845032: .018 -> .005; 820301: .101 -> .060) are runs that hit the time limit: steps the search would have made. The small gains (< 1.3 nats) are ties and go either way. So it is worth having as a last step when the clock stopped the search, not as a repair of the search itself (table: results/true_sampler/certificate_gain.txt).
5. **Two-sided bound on simulated data.** If the truth is drawn from the prior, it is an exact draw from the posterior of its own data. Annealed chains from the prior give log Z a lower bound on average, the same chains run backwards from the truth an upper one; the gap bounds the error of the sampler (Grosse, Ghahramani, Adams, arXiv 1511.02543; KL version: Grosse, Ancha, Roy 2016; abstracts read). It needs only reversible moves, so it fits our discrete space. It needs a model one can draw from: linear output without free constants qualifies (the evidence depends only on quantities that no longer contain the intercept and sigma). Free constants and exp output do not, until they have proper priors. Use: a mark of part B.
6. **Growing N, linear terms [T].** Fixed finite list of equations, normal noise, one true and smallest equation in it, Z'Z / N -> a positive definite matrix for all terms together. Log odds of the true equation against another one: = (extra terms / 2) log(1 + N) + (N - 1) / 2 * log((1 + N rss' / tss) / (1 + N rss / tss)). If the other lacks a true term, rss' / rss stays above 1 and the odds grow like exp(c N). If it only adds terms, the second part stays bounded in probability and the odds grow like N^(extra / 2). So the posterior probability of the truth goes to 1. Slow for extra terms: about 5 nats per term at N = 50,000 in the check. (Fernandez, Ley, Steel 2001 treat general g; text not opened, conditions not compared.) Nothing is claimed for free constants, exp output, or p growing with N. That the SEARCH finds the truth is not part of the theorem.

## Theory and code, item by item
Written and checked by theory_table.py: every term of the score is in the first table, every item of the theory in the second, and nothing is left over.
<!-- table: theory_table.py -->
| code | theory | status |
|---|---|---|
| model.py:175 `lgamma(K + 1)` | the K! orders of a sum are one equation; with equal trees the c! optima of their constants make up for the missing orders | T; A for the sorted order (pointer prices) |
| model.py:175 `log(s.P.stop)` | P(no further root), once per equation | C |
| model.py:175 `K * s.P.root` | P(a further root), once per root | C |
| model.py:175 `log(s.P.exp_output if top else 1 - s.P.exp_output)` | is the top node eml(., 1)? | C |
| model.py:175 `bits(trees, s.p, s.w, s.P)` | code length of the roots, below | T: a sum over roots |
| model.py:175 `- LN2 *` | bits to natural logs | T |
| model.py:63 `L["x"] + np.log2(p) if e[0] == "x"` | input: one word, then which of the p | C, T (uniform) |
| model.py:63 `L["1"]` | the constant 1 | C |
| model.py:64 `L["pointer"] + np.log2(len(seen))` | a part written before: one word, then which one | C; counts unfinished parts too: still sums to <= 1 (T) |
| model.py:64 `P.nest * inside` | price of a piece below the top of its term (default 0) | C |
| model.py:67 `L[e[0]]` | a word of the dictionary: a collapsed eml network | C (price), T (it is one) |
| model.py:67 `P.cf if len(e) == 2` | constant: free | C |
| model.py:67 `P.cr + rat_bits(e[2])` | constant: a fraction, cheap ones shorter | C, T (sums to <= 1) |
| model.py:67 `sum(b(k, inside or not c) for k in kids(e))` | code of a tree = its node, then its parts | T (prefix code) |
| model.py:68 `np.log2(W0 / w) if e[0] == "x" else np.log2((1 - W0) / (1 - w))` | root: plain input with share w, or the grammar | C (w), T (a mixture of two codes) |
| model.py:153 `s.c0 + (s.N - 1 - d) / 2 * np.log1p(s.N) - (s.N - 1) / 2 * np.log1p(s.N * rss / s.zz)` | evidence: intercept, coefficients (g = N) and sigma integrated out | T for linear terms; A for free constants and exp output |
| model.py:151 `s.c0 - rss / 2 - (d + 1) / 2 * np.log(s.N)` | Poisson evidence | A (BIC) |
| model.py:152 `s.c0 + hyper(s.N, s.N - 1, d, max(rss / s.zz, 1e-15))[2] if d else s.c0` | the same with a prior on g (not the default) | C (prior), T (integral) |
| model.py:158 `not (np.isfinite(D).all() and np.abs(D).max() < 1e12)` | columns above 1e12 at the start are refused | C, numerical; not in the theory |
| model.py:173 `sv[-1] > RANK * sv[0]` | two ways to write one function: refused | C, numerical stand-in for T (equal functions) |
| model.py:184 `for d in range(NST if any(map(nth, trees)) else 1):` | best of 4 fixed starts for free constants | A: a missed optimum lowers the evidence |

| theory | code | how |
|---|---|---|
| network of eml nodes | model.U, model.B | each name evaluated as an eml network: check_theory.py T9 |
| prior sums to at most 1 | Prior.__init__ | asserts on the table; check_theory.py T1, T2; not proved for parts shared between terms |
| dictionary and prices | PRIOR | the user's table |
| posterior shares on the scored set S | post.shares | exp(lp) / sum |
| lower bound log sum_S p(y, G) | bench_unified.fit1 | logZ |
| reported equation = shortest total description | bench_unified.fit1 | max lp, then rounding of constants on the same score, then the intercept test (C, outside the score) |
| equal functions: the shortest form | infer.Model.state | one tree per class a + b t (A) |
| finite on the box: part of the prior | infer.Model.finite | applied to S after the search (T: same as renormalising the prior; A: at fitted constants) |
| choice of S | infer.fast | peel, chains, polish: no effect on validity (T) |
| credible intervals | post.given | T for linear terms, else A |
| noise family with the larger sum | bench_unified.fit | C |
<!-- end -->
