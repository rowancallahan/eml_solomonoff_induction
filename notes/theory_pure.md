# The theory on one page
**Object.** An equation is a network of one node, eml(x, y) = exp(x) - ln(y), with the inputs and 1 at the bottom. We never write such networks out. Parts of them are collapsed and get a name:
- a **word** is a named part: +, *, exp, ln, sine, square;
- a **term** t is a tree of words over the inputs: x3, x1 x2, sin(x2). An input alone is a *plain* term, every other term is *formed*;
- a **number** is a part without inputs. Numbers are not listed but integrated over a density; a number inside a term costs a word plus this integral.

An equation G is a set of K terms, k of them plain:  **mean of y = a + b_1 t_1 + .. + b_K t_K**, or exp of this sum (one more node on top).

**Prior.** Toss a coin: with probability h there is one more term, else stop. Each term is plain with probability w, else formed. Plain terms are drawn from the p inputs without repetition. A formed term t has probability 2^-L(t), L its length in bits: the prices of its words added up. The order of the terms does not count. So

    p(G) = (1 - h) h^K  *  C(K, k) w^k (1 - w)^(K - k)  *  1 / C(p, k)  *  (K - k)! * product of 2^-L(t) over the formed t
           how many        plain or formed                which inputs   which formed terms

times 4/5 for a plain sum or 1/5 for exp of the sum. All p(G) together sum to at most 1.

**Coefficients.** Terms are standardised (mean 0, variance 1 on the data). Every b is normal with mean 0 and variance tau times the noise variance, tau = min(1, r / K): one coefficient is about as large as the noise, and K of them together carry a signal of at most r times the noise. r is unknown: .1, .3, 1, 3, 10 or 30, equally likely, averaged out. The intercept a is flat, the noise level s has density 1 / s. This works for any K, also with more terms than rows.

**Posterior.** p(G | y) = p(G) p(y | G) / (the same summed over all G). The evidence p(y | G) is the probability of the data with a, b and the noise level averaged out, not tuned.

**What is reported:** the most probable equation, i.e. the shortest description of the data: bits for G plus bits for y given G.
**What is predicted:** at a new point every equation gives a value, weighted by its posterior probability. We take the middle of these values (the weighted median). The equation is for reading, the median for predicting. With much data one equation holds nearly all the weight and the two agree.

**What the program does.** It scores a finite set of equations and shares the probability among them. That is the closest possible answer on this set. It has two errors: equations never scored, and evidence that is a formula and not an integral when a number sits inside a term or exp is on top.

**Three choices are yours.**
1. **The words and their prices.** A cheap word says: people have met this pattern in nature before. Making words inside words dearer says: rather several separate terms than one nested one.
2. **What you know about the number of terms.** *Few*: h = w = 1/2 (today's program, but for the deviations in the settings table below). *Unknown*: h and w may be anything between 0 and 1, all values equally likely, and are averaged out ("adaptive"; proposed, not built).
3. **The noise:** normal, normal on ln y, or counts.

**Few or unknown?** Bits for an equation of k plain terms, 100 inputs:

| k | 0 | 1 | 2 | 3 | 5 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|---|---|
| few | 1.0 | 9.6 | 17.3 | 24.3 | 37.2 | 65.0 | 146 | 201 |
| unknown | 1.0 | 10.2 | 17.4 | 23.6 | 34.1 | 54.5 | 99.5 | 20.0 |

Up to three plain terms the two priors agree within 1 bit. "Few" all but forbids that every input has a small effect; "unknown" allows it for 20 bits.

---
# Behind the page
Labels: **[T]** theorem, **[A]** approximation, **[C]** choice. Every formula is checked by `python check_pure.py` (10 s); (n) is the number of the check. Nothing here has been built into model.py or infer.py.

## The formulas in full
- **Both coins.** Few: (1 - h) h^K = 2^-(K+1) and w^k (1 - w)^(K-k) = 2^-K. Unknown: averaging over h gives 1 / ((K+1)(K+2)), averaging C(K,k) w^k (1-w)^(K-k) over w gives 1 / (K+1), whatever k (1). So

      unknown:  p(G) = 1 / ((K+1)^2 (K+2))  *  1 / C(p, k)  *  (K-k)!  *  product of 2^-L(t)      (times 4/5 or 1/5)

  This removes two numbers from the prior and adds none.
- **Length of a formed term**, bits: L(t) = sum over its nodes - .18. Node prices today: input 3.12 + log2 p, the constant 1: 4.12, + * exp ln: 4.12, - / square: 4.62, 1/x and root: 5.12, sine and cosine: 5.62, cube and negative: 6.12, eml itself: 3.12; a number inside (c * t or c + t): 4.12, and .42 more if it is free, 2.09 more plus its own length if it is a fraction. A part written before in the equation costs 3.12 + log2(number of parts so far) instead. The -.18 = log2(1 - 2^-3.12) removes plain inputs from this list: they are counted by w.
- **Evidence** (normal noise; N rows, centred y, Z = the K standardised terms), relative to the equation without terms (6):

      ln E(tau) = -1/2 ln det(1 + tau Z Z')  -  (N-1)/2 ln [ y' (1 + tau Z Z')^-1 y / y'y ],     evidence = mean of E(tau) over the six r

  Normal noise on ln y with exp on top: the same on ln y. All else is approximated around the best fit [A].
- **A free number inside a term** has no proper prior today: the formula charges about 1/2 ln N nats, as if its prior were centred on the fit. The page does not hide this: it is misfit 3.

## Theorems
**1. The prior sums to at most 1 [T] (2).** Trees: let the shares 2^-price of the symbols at a node sum to at most 1, and let m_d be the total share of trees of depth at most d. Then m_0 = 0 and m_(d+1) <= phi(m_d) <= phi(1) <= 1, with phi(m) = sum over symbols of share * m^(number of children). Leaving out plain inputs and dividing by 1 - 2^-3.12 keeps this. Sets: K - k draws from the formed terms in any order; a set of different terms has (K-k)! orders, so all sets together have at most (sum of 2^-L)^(K-k) <= 1. The C(p, k) sets of k inputs have 1 / C(p, k) each. The first two factors sum to 1 over k and K. Averages over h and w of priors that sum to at most 1 do so too. (Two equal terms with free numbers are told apart by their numbers: the factor 2 of the orders is cancelled by the two equal optima.)

**2. The closest answer on a scored set [T] (9).** S scored, P the posterior, P(S) = its share of S. For any distribution q on S: KL(q || P) = KL(q || P restricted to S) - ln P(S). The first part is 0 only for the renormalised posterior. So this answer is the closest, its distance is -ln P(S), and scoring more never makes it worse.

**3. Fast = exact + two errors [T] (9).** m = 1 - P(S) is the share never scored; e_G = error of the log evidence of G, at most e in size; s(G) = stated share. Then P(G) = (1 - m) s(G) exp(-e_G) / sum over S of s exp(-e), hence **(1 - m) exp(-2e) s(G) <= P(G) <= (1 - m) exp(2e) s(G)**.
Proof: write P(G) = prior * evidence / Z and use that S holds (1 - m) Z. The program does not know m; it can state the upper bound only.

**4. "Unknown" can lose little and gain much [T] (8).** For every equation p_unknown(G) >= 4/9 p_few(G). So on ANY data the total probability of the data under "unknown" is at least 4/9 of that under "few" (.81 nats), given the same evidence formula.
Proof: the ratio unknown / few is 2^(2K+1) / ((K+1)^2 (K+2) C(K, k)). At K = 0, 1, 2, 3, 4 its minimum over k is 1, 2/3, 4/9, 8/15, 128/225. From K to K + 1 the largest C(K, k) at most doubles, so the minimum grows at least by 2 (K+1)^2 / ((K+2)(K+3)), which is above 1 for K >= 3. The gain has no limit: 181 bits for all of 100 inputs.
This bounds the probability of the data, not the squared error of one prediction; the toy below shows a loss of the latter.

**5. The six sizes r cost little [T] (6).** Evidence >= E(tau = 1) times the share of the r with r >= K. So at most ln 2 nats are lost for K <= 3, ln 3 for K <= 10, ln 6 for K <= 30. (Proof: a mean of positive numbers is at least the part of it with tau = 1.) Above K = 30 tau never reaches 1.

**6. Link to today's coefficients [T] (6).** Today's (Zellner's) prior is b ~ N(0, N s^2 (Z'Z)^-1). For one term, or uncorrelated terms, Z'Z = N * identity, and this IS the page's prior with tau = 1. For correlated terms it is not.

**7. Growing N [T for the assumptions stated; illustrated by (10)].** Finite list of equations without free numbers; normal noise; the true one in the list and, among the equations that contain all true terms, the only one with fewest terms; the correlation matrix of all terms tends to a positive definite one. Then the posterior probability of the true equation tends to 1, for "few" and "unknown".
Proof: for fixed tau, ln det(1 + tau Z Z') = K ln N + O(1), and y'(1 + tau ZZ')^-1 y = rss + O(1). So ln E = -K/2 ln N - (N-1)/2 ln(rss / y'y) + O(1) in probability, and the mean over six fixed r keeps this. An equation that lacks a true term has rss larger by a fixed factor > 1: it loses at a rate proportional to N. One with extra terms gains only O(1) in the second part and loses 1/2 ln N per term. The prior does not depend on N, so it drops out. For extra terms this is slow: mean probability of the truth .12, .75, .94, .98 at 50, 500, 5,000, 50,000 rows ("unknown"; "few": .12, .86, .97, .99).
Consequence: report and prediction agree in the limit. Nothing is claimed for p growing with N, nor that a search finds the truth.

**8. More terms than rows [T] (7).** The page's evidence is finite and proper for every K and N: 1 + tau ZZ' is an N x N matrix with all eigenvalues at least 1. Today's prior stops there: it needs Z'Z to be invertible, so K <= N - 1; and at K = N - 1 every y is fitted exactly, rss = 0, and its evidence is (1 + N)^0 = 1 for EVERY y: the data say nothing.
What p > N does not give: coefficients along directions the rows do not contain stay at their prior, mean 0. Prediction shrinks towards the mean of y; the data cannot name the terms there, and neither prior changes that.

**9. Why the median [T] (11).** With the weights fixed, the weighted mean has the smallest expected squared error, if it exists; the weighted median has the smallest expected absolute error. With exp on top and s unknown, the exponent at a new point is Student t given the data, and E exp(t) is infinite: t has power tails, exp grows faster. One such equation with any weight makes the exact mean infinite. The median always exists. For a sum without exp both exist, and the mean is then the right one for squared error. Using the median everywhere is a choice [C]: one rule.
(In practice each equation gives its fitted value, not its full distribution: the runaway members of notes/predict_avg.md are the finite trace of the same fact.)

## Separate terms or nesting
"Unknown" makes a further separate formed term cheaper than "few" does: by .4 bits from 1 to 2 terms, 1.1 from 3 to 4, never more than 2 (12). That is the owner's direction but not its size: sin x1 + ln x1 needs 11 to 16 bits to come before sin(ln x1) (notes/theory.md). So the count of terms cannot replace the price on words inside words (`nest`); that belongs to choice 1. Today it is 0.

## The open problem on a toy
60 plain inputs, noise 1, signal variance 3 (3 large + 57 small: 6); 8 data sets per cell; `pure_2x2.py`, 3,000 steps at 6 temperatures, output in results/pure_2x2.txt. Numbers: error of the prediction / signal variance, best equation / average over equations. "Coefficients" = the page's in place of today's; "coins" = unknown in place of few.
| truth, rows | today | coins only | coefficients only | both = "adaptive" | all inputs, page's coefficients |
|---|---|---|---|---|---|
| 3 large, 40 | .170 / .251 | .132 / .137 | .327 / .234 | .447 / .235 | .665 |
| 3 large, 100 | .010 / .010 | .010 / .010 | .011 / .011 | .011 / .011 | .313 |
| 3 large, 200 | .006 / .007 | .006 / .007 | .006 / .007 | .006 / .007 | .123 |
| 60 small, 40 | 1.102 / 1.047 | 1.102 / 1.009 | 1.099 / 1.040 | 1.099 / .798 | .680 |
| 60 small, 100 | 1.034 / .863 | 1.012 / .791 | .989 / .819 | .341 / .284 | .265 |
| 60 small, 200 | .774 / .523 | .335 / .239 | .491 / .340 | .124 / .128 | .124 |
| 3 large + 57 small, 40 | 1.046 / .870 | 1.021 / .834 | 1.041 / .844 | .998 / .574 | .580 |
| 3 large + 57 small, 100 | .478 / .391 | .412 / .291 | .462 / .365 | .197 / .197 | .197 |
| 3 large + 57 small, 200 | .301 / .240 | .173 / .120 | .260 / .193 | .073 / .080 | .073 |

- **Averaging alone is not enough.** Under today's prior the average is better than the best equation (60 small effects, 100 rows: .86 against 1.03) and still far from what is possible (.27). The prior keeps the weight on 1 to 14 terms.
- **Both changes are needed.** Coins alone get part of the way at 200 rows and little at 40; coefficients alone get less in most cells. Together they come close to "all inputs" where all inputs act, with 100 rows or more. With 40 rows and 60 small effects a gap stays (.80 against .68).
- **With 3 large effects** and 100 rows or more nothing is lost. With 40 rows the average is as good as today's within the scatter of 8 sets, but the best single equation is worse (.45 against .17).
- **Report and prediction part company** when rows are few: with 40 rows and 60 small effects the best equation is nearly empty (0.2 terms) while the average equation has 27. "All inputs" as a single extra equation would not give this average (its log posterior was about 10 nats below the best in a smaller run).
- Sampler error: the two halves of a chain differ by up to .10 (40 rows) and .02 to .08 elsewhere where many inputs act, so read one digit. Predictions are means over equations here, not medians (no exp on top). No formed terms were in the toy.

## What does not fit
1. **Adaptive is not free, and one all-inputs state is not enough.** The gain with few rows comes from a great many equations of middle size. A search that keeps the best ones does not collect them: a sampler over sets is needed. Today's search is not one.
2. **A few large and many small effects at once.** All coefficients of an equation share one size tau. So the many small ones and the few large ones cannot both have their natural size. "Equation + background" (background.py) has two sizes; it is NOT a case of this theory. Folding it in needs a second size per equation, one concept more. In the toy the loss from one size was not visible.
3. **Free numbers inside a term** have no proper prior. Proper ones were tried and lost right answers (0 : 3 and 0 : 5 on 50 laws, notes/laws_constants.md). Theorems 1 and 7 do not cover these equations.
4. **Correlated terms: the coefficient prior is not today's.** Score differences at 200 rows, 3 terms, correlation .5: median .4 nats, 5% to 95%: -24 to +14; correlation .9: -73 to +35 (6). They are large when the noise is small. How many answers change is unknown. The page's prior also depends on how a sum is split: x1 (c + x2) and x1 x2 + c x1 are the same functions but score differently; today they score alike. I found no prior that keeps today's scores and works for K >= N.
5. **The prices do not follow from the network.** One node is a true description of every equation, but the depth or size of the eml network is not the price: with eml sizes as prices 111 instead of 211 of 240 classic laws were found (notes/theory.md). Depth enters only as "each word inside a term costs". The pretty sentence "everything stems from depth" is not what the program does.
6. **The most probable equation can be unreadable.** If all inputs act and there are rows enough, "unknown" reports all of them. That is the honest answer, but not a short law. A user who wants one must choose "few".
7. **Two equal functions are two equations here.** Exactly, their probabilities should be added; the program keeps the shortest form.
8. **Terms are standardised with the data's own mean and spread**, so this prior is a prior given X, and "finite on the range of the inputs" is part of it.
9. **Choices the page does not offer** but that are there: 4/5 : 1/5, the unit "one coefficient is as large as the noise", the six r, equal odds inside "unknown".

## Today's program = this theory with these settings
| piece of the theory | today's setting | status |
|---|---|---|
| words and prices | table PRIOR in model.py, nest = 0 | exact |
| h, w | 1/2, 1/2 | exact (3) |
| which inputs: 1 / C(p, k) | k! / p^k, drawn with repetition | small contradiction: .2 nats too dear at 7 of 100 inputs, 140 bits at all 100 (3) |
| formed terms: (K-k)! product 2^-L | the same | exact; a sorted order with pointers is an approximation |
| exp on top | 1/5 | exact |
| coefficients | g-prior, g = N | equal at tau = 1 for one or uncorrelated terms, else **contradiction** (misfit 4) |
| a, s | flat, 1 / s | exact |
| evidence, no free number, normal noise (or ln y with exp on top) | closed form | exact for its own prior |
| evidence, else | Laplace; Poisson: BIC | approximated |
| equal functions | shortest form only | approximated |
| sum over all equations | sum over those scored | approximated (theorem 3; m unknown) |
| reported equation | the most probable, then numbers rounded on the same score | exact on the scored set |
| test whether a = 0 | separate test after the fit | outside the theory |
| prediction | the reported equation, not the median | approximated; equal within noise on 267 simulated and 28 real sets (origin/predict-avg) |
| noise family | the one with the larger sum | outside: their densities of s are improper, so the ratio is a convention |
| `linear_only`, k < p (class Linear) | w = 1, h unknown, inputs without repetition: exactly 1 / ((K+1)(K+2)) / C(p, K) up to a constant (5) | prior on sets exact; coefficients: g-prior, contradiction as above |
| `linear_only`, k = p; "many small effects" (`dense`) | the same prior on sets at K = p; coefficients exactly the page's (6) | exact |
| `dense` beside the equations | compared by evidence, printed as a line | a state of "unknown", not of "few"; today it has no price |
| background | second size of coefficients | outside (misfit 2) |

So the program holds two priors: "few" for equations, and "h unknown" for linear_only and dense. "Unknown" is the one prior of which the second is the part with plain terms only.

## Proposal "adaptive": what would change in the scores
1. **Prior of G.** Add ln p_unknown(G) - ln p_few(G) = (2K+1) ln 2 - 2 ln(K+1) - ln(K+2) - ln C(K, k), and ln[p^k / (k! C(p, k))] for the inputs drawn without repetition. The first part is never below -.81 nats and grows by up to 2 bits per term.
2. **Coefficients.** The page's evidence instead of the g-prior. Without it the change of 1 brings only part of the gain (toy).
3. **Set S.** Equations of middle size must be summed, by sampling sets of terms, not only listed. This is the costly part.
4. **Prediction.** The weighted median; the reported equation stays the most probable one.
Everything else stays. Not tested on any benchmark. The toy says where to look; it does not say that real data gain. Class Linear's average closed 98% of the gap to lasso on 25 wide real sets (origin/synthesis, notes/real_loss.md); that is the plain-terms part of this setting, with today's coefficients for k < p.

**Literature.** Averaging over an unknown share of variables is the multiplicity correction of Scott and Berger (Annals of Statistics 38, 2010, 2587-2619; abstract-level reading only, the exact formula 1 / ((p+1) C(p, k)) was not checked there). That a log-t distribution has no finite moments: Fabrizi and Trivisano (Scandinavian J. Statistics 2016; seen in a search result, not read).
