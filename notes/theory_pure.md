# The theory on one page
**One object.** Every equation is a network of one node, eml(x, y) = exp(x) - ln(y), with the inputs x_1 .. x_p and the number 1 at the bottom. Sums, products, sine and numbers are parts of such networks.

**One rule.** Before the data a network is as likely as it is short; after the data,

    p(G | y) = 2^-L(G) p(y | G) / (the same summed over all G),      L = length in bits.

p(y | G) is the evidence: the probability of the data with coefficients and noise level averaged out, not tuned.

**The start knows nothing.** Build a network by tossing a coin at every place: node or end. At an end take one of the p + 1 symbols, all equally likely. This costs 1 bit per node and 1 + log2(p + 1) bits per end. All finite networks together have probability 1.

**Four changes turn it into our prior.** The rule never changes, only L.

| change | what we say with it | bits |
|---|---|---|
| **1 names** | people have met this pattern before: it gets a word | product 29 -> 4, sine 729 -> 6 (3 inputs) |
| **2 numbers** | a part without inputs is just a number: average over its value | a density in place of a list |
| **3 the top** | laws are mostly sums of separate terms, and terms mostly plain inputs | each term of a sum 7.7 cheaper; plain input 2.1 cheaper, any other term .8 dearer |
| **4 same function** | the order of the terms means nothing | log2 K! less for K terms |

**The result: today's prior.** An equation is a + b_1 t_1 + .. + b_K t_K, or exp of this sum:

    p(G) = 2^-(K+1)  *  K!  *  product of 2^-L(t)  *  (4/5 for a plain sum, 1/5 for exp of it)
    L(t) = 1 + log2 p for a plain input, else .8 + the prices of its words.

All p(G) together have a finite sum (proved; about .7, estimated), which is all the rule needs.

**What is reported:** the most probable equation, that is the shortest description of equation and data together. **What is predicted:** its value.

**What the program does.** It scores a finite set of equations and shares the probability among them: the closest possible answer on that set. Two errors remain: equations never scored, and evidence that is only approximate when a number sits inside a term or exp is on top.

**Three choices are yours.**
1. **Which patterns to expect:** the words and their prices.
2. **What a law looks like at the top:** how many terms, how many of them plain inputs, how often exp.
3. **What noise is:** normal, normal on ln y, or counts.

---
# Behind the page
**[T]** theorem, **[A]** approximation, **[C]** choice. Checks: `python check_path.py` (the derivation, 2 s; lines 0 to 3, P and E) and `python check_pure.py` (the rest, 10 s; numbers 1 to 12), `python check_sum.py` (the total of the prior, 30 s). Nothing in model.py or infer.py was changed: the end of the path is the program as it is.

## 0. The start
P0(T) = 2^-L0(T), L0 = n + (n + 1)(1 + log2(p + 1)) for a network with n nodes; it has n + 1 ends.
**[T] The total is exactly 1.** Let m be the total of all finite networks. The first place is an end with 1/2 or a node with two networks below, so m = 1/2 + m^2/2, and m = 1 is the only solution. (Check 0: networks of up to n nodes hold 1 - 1 / sqrt(pi n) for large n.)
This branching is exactly critical: with any more nodes than ends some networks would never end. That matters in step 1.
Networks are evaluated in complex numbers with the principal logarithm: ln, difference, product and sine pass through them. The program computes in real numbers: a word gives the right value, but a network written in bare eml nodes is refused where a logarithm inside it meets a negative number (x1 - x2 in bare eml at (-2, 1): complex -3, program: no value). A word agrees with its network except at isolated points of its arguments (proofs in lean/).

## 1. Names
A word is a network with holes for its arguments. An equation written with words is a **spelling** d; writing every word out gives a pure network T = <d>. In the new prior every place holds an end, a node or a word, with share 2^-price:

    P1(T) = sum over all spellings d of T of 2^-L1(d),      L1(d) = sum of the prices of its symbols.

- **[T] Valid for every table of prices whose shares sum to at most 1.** Then all spellings sum to at most 1 (m_(d+1) <= sum of share * m_d^(arguments) <= 1 at every depth d), and every spelling writes out to one network, so adding up the spellings of each network keeps the total. Overlapping and nested words need no special rule: they are different spellings and are added.
- **[A]** The program keeps the shortest spelling it meets, not the sum. So prior x evidence is a lower bound for every network. After dividing by the sum a stated share can be off either way: what has many spellings loses, the rest gains.
- **[T] As rewards.** For a spelling of T:

      L1(d) = L0(T) - sum over the symbols of [ r + (c_i - 1) L0(argument i) for every argument i ]

  r = price of the word's own nodes and ones in the start language, less its price in our table; c_i = how often the word uses argument i. For words that use each argument once this is a tilt: 2^(r n) for n occurrences. **For square, cube, sine and cosine it is not a constant reward**: the repeated argument is also saved, and that depends on its length.
- **[T] A reward must be paid for.** Give one word of one argument a share e > 0 and change nothing else: the total m would have to solve m = 1/2 + e m + m^2/2, which has no real solution. The sum is infinite, however small the reward, because the start is critical. So P0 cannot simply be multiplied by rewards and renormalised; the plain symbols must get dearer. Today every price carries the same fee of **2.12 bits**, log2 of the sum of the raw shares, and the shares then sum to 1.

The table (check 1), 3 / 100 inputs. The reward is our belief in numbers:

| word | nodes | uses of its argument(s) | bits in eml | our price | reward |
|---|---|---|---|---|---|
| exp | 1 | 1 | 4 / 9 | 4.1 | 0 / 5 |
| ln | 3 | 1 | 12 / 26 | 4.1 | 8 / 22 |
| - | 5 | 1, 1 | 17 / 36 | 4.6 | 12 / 31 |
| product | 8 | 1, 1 | 29 / 62 | 4.1 | 25 / 57 |
| ratio | 8 | 1, 1 | 29 / 62 | 4.6 | 24 / 57 |
| square | 8 | 2 | 29 / 62 | 4.6 | 24 / 57, and the second copy |
| negative | 8 | 1 | 32 / 69 | 6.1 | 26 / 63 |
| 1/x | 8 | 1 | 32 / 69 | 5.1 | 27 / 64 |
| sum | 13 | 1, 1 | 49 / 105 | 4.1 | 45 / 101 |
| cube | 16 | 3 | 58 / 123 | 6.1 | 52 / 117, and two copies |
| root | 25 | 1 | 100 / 216 | 5.1 | 95 / 211 |
| cosine | 142 | 2 | 565 / 1222 | 5.6 | 559 / 1216, and the second copy |
| sine | 183 | 2 | 729 / 1577 | 5.6 | 723 / 1571, and the second copy |

| plain symbol | start | now |
|---|---|---|
| eml node | 1 | 3.12 |
| an input | 1 + log2(p + 1) | 3.12 + log2 p |
| the number 1 | 1 + log2(p + 1) | 4.12 |

**Every price, exactly:** fee 2.1151 + 1 for eml, for an input (and log2 p) and for a part met before; + 2 for the number 1, +, product, exp, ln, "c *" and "c +"; + 2.5 for -, ratio, square; + 3 for 1/x, root; + 3.5 for sine, cosine; + 4 for cube, negative. A free number: .4150 more. A fraction: 2.0854 + 1 + 2 log2(|numerator| + 1) + 2 log2(denominator) more. This is the whole dictionary.

These are the networks we know, not the shortest ones: the rewards are upper limits. **The prices do not follow from depth.** With true eml sizes as prices 111 instead of 211 of 240 classic laws were found (notes/theory.md). The rewards ARE the knowledge that is added.
- **Parts met before.** A part that starts with a word or eml, holds no free number and was already written costs 3.12 + log2(number of different such parts so far; inputs and the number 1 are not such parts), always, also when writing it again were shorter. The terms are read in a fixed order (sorted as text in the program's notation); this moves such a price a little. This is one more kind of spelling: it writes out to a copy, so P1 stays valid. (Parts begun but not finished are counted too; the shares still sum to at most 1.)
- **`nest`**: a further charge for a word inside a word, so "rather separate than nested". A negative reward; valid for every nest >= 0. Today 0.

**The networks behind the words**, so that the table can be rebuilt. Reverse Polish: E takes the two entries before it, eml(left, right); a, b = arguments; <word: ..> = that word's network with its arguments filled in. Each value was checked at three points.

    exp      a1E
    ln       11aE1EE
    a - b    11aE1EEb1EE
    -a       111a1EEE1EE11E1EE
    a b      1111bEE1EEaE1EE1E
    a / b    111bEE1EE1aE1EE1E
    1/a      111aEE1EE11E1EE1E
    a + b    <a - (-b)>
    a^2      <a a>;  a^3 = <a (a^2)>
    -1       11111EEE1EE11E1EE;  2 = <1 - (-1)>
    root     <exp: <ln a / 2>>
    i        <negative: <exp: <ln(-1) / 2>>>  (or -i, by the side of the cut; sine and cosine are the same)
    e        <exp: <a i>>, a helper;  sine = <(e - 1/e) / (2 i)>, cosine = <(e + 1/e) / 2>

## 2. Numbers
A part without inputs is a number: an eml number. The list of these is countable.
- **[T] Every fraction is an eml number:** 1, -1, sum, product and ratio are networks. A fraction c in c * t or c + t is therefore an ordinary word, price as above. That is step 1 again.
- **[T] A free number is a limit, not a reward.** Give the fractions with denominator n weights proportional to a continuous density f that lies below some integrable function falling in |c|. As n grows, the evidence averaged over them tends to the integral of p(y | c) f(c), if the evidence is bounded and continuous in c but for a set of measure 0. (Under the condition on f the sums of f(i/n)/n tend to its integral, so the weights tend to f in distribution; check 2. Without it this fails: a density with ever narrower spikes at the integers is a counterexample.) But no finite reward does it: f gives every single number probability 0, the start gives each eml number more than 0.
- So this step changes the space: values are added as new ends. Price of a free number: 4.12 + .42 for "c *" or "c +", and then its density. The networks made of 1 and eml alone stay possible; none is removed.
- Which density: see "What the path does not reach". Coefficients have a proper one, numbers inside a term do not.

## 3. The top
With steps 1 and 2 alone a + b_1 t_1 + .. + b_K t_K is a tree of "+" and "c *". We give the last levels their own shares **[C]**:

| at the top | after step 2 | now |
|---|---|---|
| K terms with their coefficients and the constant a | 8.66 K + .42, K >= 1 | K + 1, and .32 for "no exp on top" |
| a plain input as a term | 3.12 + log2 p | 1 + log2 p |
| any other term t | L1(t) | L1(t) + .82 |
| exp of the whole | 4.12 | 2.32 |

- So each term costs 7.66 bits less (check 3). **That is "more length for less nesting", in numbers**: at the top, not inside terms.
- The plain input has share 1/2 among the terms; the table of step 1 alone gives it 2^-3.12 = .115.
- **[T] Valid:** the shares at the top sum to 1: sum over K of 2^-(K+1), 1/2 + 1/2 for the kind of term, 4/5 + 1/5.

## 4. The same function
Networks that compute the same function have the same evidence, so the probability of a function is the sum over all its networks **[T]**.
- The K! orders of a sum are counted: the factor K!. **[T]** With different terms and no part shared between them, K! * product is the sum over the orders, at most (sum of 2^-L)^K, so the total stays at most 1. (Equal terms with free numbers: the 2 orders of a pair are cancelled by the 2 equal optima of its numbers.)
- **When terms share a part** the price depends on the order, and the program takes K! times the price of the sorted order. What depends on the order is little: every shared part is written out once and pointed to equally often in any order **[T]**; only "number of parts so far" differs.
  **The sum is finite [T].** Every order is a prefix code, so the prices of all ordered sequences of K terms sum to at most 1. The sorted ones are some of them, so the sets of K terms have at most K!. The coefficient prior exists only for K <= N - 1 (theorem 4). Total <= c = sum over K < N of K! / 2^(K+1).
  **That is all Bayes' rule needs.** Dividing by a finite sum changes no odds and no posterior share, and the evidence of the plain sum is at most a fixed number for given y (rss = 0), so the posterior has a finite sum too. c is far too large to say more than "finite".
  **Its size, estimated:** .68, .72 and .73 with 1, 5 and 100 inputs, by drawing equations up to 10 terms (`check_sum.py`, 120,000 draws for each K; trees above 300 symbols and fractions beyond 59 left out; a separate program of theory-check gives the same two digits. No smaller error is claimed: single draws can weigh several hundred). The same sum with the true sum over orders is equal within the error. So "at most 1" holds by a wide margin in the estimate; it is **not proved**, since rare equations with a large excess can escape a sample.
- All other equal forms: only the shortest is kept **[A]**, a lower bound. Forms with free numbers are not compared: sin(c + x) and cos(c + x) both count.
- **Not merged, though it is the same function:** "no term" and "exp of no term" are both a constant, with prior 4/5 : 1/5, and both are scored. This makes "nothing here" up to 5/4 times as probable as one form of it.

## The end is the program
**Checked (P):** 500 random equations without inner numbers (2 to 8 inputs, up to 3 terms, repeated parts, both tops) were written out in pure eml; from their length the changes 1, 3 and 4 were taken off one by one; the result is `Model.lprior` of model.py to 1e-6. The largest moved by 6,854 bits. The end formula with the prices printed above, for 1,000 more equations, most of them with numbers inside terms: equal to `Model.lprior` within .01 bits.
**[T] Every pure network T is still possible in the prior,** as the only term of an equation (the program itself refuses a term that is constant on the data, as it equals a): `1`, the inputs and eml keep their prices. It got longer by at most 2.12 bits per symbol and 3.2 at the top, hence L_end <= 2.42 L0 + 3.2. Proof: eml went from 1 to 3.12, an input by less than 2.12, the number 1 by at most 2.12; the top adds 2 + .32 + .82. T has 2n + 1 symbols and L0 >= 3n + 2.
**The other way there is no such factor.** With words that use each argument once L0 is at most a constant times L_end. Words that repeat their argument, and parts met before, can double the network at every use: L0 can grow exponentially with L_end.
**[T] The data overrule the path.** For a fixed equation all these changes are a fixed number of bits, while the evidence against a wrong equation grows in proportion to N (theorem 3).

## The evidence in full
N rows; d = K + the number of free numbers inside terms; rss = squared error at the best fit, tss = that of the mean.
- **Normal noise, plain sum.** Flat density on a, d(s^2) / s^2 on the noise, b ~ N(0, N s^2 (Z'Z)^-1) with Z the centred terms:

      ln p(y | G) = lnGamma((N-1)/2) - (N-1)/2 ln(pi tss) - 1/2 ln N + (N-1-d)/2 ln(1 + N) - (N-1)/2 ln(1 + N rss / tss)

  Exact for d = K. With free inner numbers rss is the best fit over them too [A].
- **Normal noise, exp on top:** the same formula with the errors of y around exp(sum) [A].
- **Normal noise on ln y:** the same formula for ln y around ln(mean), tss of ln y, minus sum of ln y (so that it is a density of y). Exact with exp on top and no free inner number, else [A].
- **Counts (Poisson):** ln p(y | best fit) - (d+1)/2 ln N [A]. The mean is the plain sum itself, or exp of it.
- The best fit starts from 4 fixed starts if there are free inner numbers; a missed optimum makes the evidence too low [A], or 0: see the faults in the table.

## Theorems on the answer
**1. The closest answer on a scored set [T] (9).** S scored, P the posterior, P(S) the share of S. For any distribution q on S: KL(q || P) = KL(q || P restricted to S) - ln P(S). The first part is 0 only for the renormalised posterior. So this answer is the closest, its distance is -ln P(S), and scoring more never makes it worse.

**2. Fast = exact + two errors [T] (9).** m = 1 - P(S), the share never scored; e_G = error of the log evidence of G, at most e in size; s(G) = the stated share. Then P(G) = (1 - m) s(G) exp(-e_G) / sum over S of s exp(-e), hence **(1 - m) exp(-2e) s(G) <= P(G) <= (1 - m) exp(2e) s(G)**.
Proof: P(G) = prior * evidence / Z, and S holds (1 - m) Z. The program does not know m.

**3. Growing N [T for these assumptions] (10).** A finite list of equations without inner numbers; normal noise; the true one in the list and the only smallest one among those that contain all true terms; the correlation matrix of all terms tends to a positive definite one. Then the probability of the true equation tends to 1.
Proof: with rss the squared error of the least-squares fit, tss that of the mean, today's evidence relative to "no terms" is

    ln E = (N-1-K)/2 ln(1 + N) - (N-1)/2 ln(1 + N rss / tss) = -K/2 ln N - (N-1)/2 ln(rss / tss) + O(1).

An equation that lacks a true term has rss larger by a fixed factor above 1 and loses in proportion to N. One with extra terms gains O(1) in the second part and loses 1/2 ln N per term. The prior does not depend on N. Nothing is claimed for p growing with N, nor that the search finds the truth.

**4. As many terms as rows [T] (7).** At K = N - 1 every y is fitted exactly, rss = 0, and ln E = 0 for EVERY y: the data say nothing about such an equation. Beyond it the coefficient prior does not exist. Today's prior on equations is a prior for few terms.

## What the path does not reach
1. **Coefficients: reached only given the inputs and the noise level.** b ~ N(0, N s^2 (Z'Z)^-1), Z the centred terms (Zellner's g-prior, g = N). Proper, so step 2 applies, but it uses the values of the terms on the data.
2. **The constant a (flat) and the noise level s (1 / s) are not probabilities:** they have no finite total and are no limit of priors on eml numbers with a fixed total. All equations under one noise model with a plain sum share them, so they cancel there. Between noise models they do not: "the family with the larger sum" is a convention. **Nor between the two tops under one noise model:** a is flat on the scale of y for a plain sum and on the scale of ln y below exp, and two flat densities on different scales have no defined ratio. So the odds plain sum : exp are not only 4/5 : 1/5, they contain a convention. The large gaps to the exact reference in cases 3 and 4 of notes/theory.md come from here.
3. **Free numbers inside a term have no prior at all.** The formula charges about 1/2 ln N nats, as if the density were centred on the fitted value. That uses y. Two Cauchy densities (scale 5 and 25) were tried, by ranking the equations found without them again: right answers won : lost 0 : 3 and 0 : 5 on 50 laws chosen for having such numbers, 0 : 1 and 1 : 2 on 559 open sets (notes/laws_constants.md, notes/theory.md). The honest name is an approximation that works.
4. **exp on top with normal noise, and counts:** the evidence is borrowed from the plain sum, or BIC.
5. **"Finite on the range of the inputs"** removes equations given X. As a condition on the prior this is allowed; the program applies it after the search and at fitted numbers.
6. **The test whether a = 0** comes after the fit, outside the rule.
7. **A second hypothesis stands beside the equations.** The line "many small effects" (`dense`) gives every input an independent small coefficient; `linear_only` (class Linear) has its own prior on sets of inputs, 1 / ((k+1)(k+2)) and then all sets of k alike. Neither is a point on the path: two hypotheses side by side, compared by evidence, with no prior odds between them in the theory. The program needs them because of theorem 4 and because all of 100 inputs cost 341 bits under the main prior.

## Rules of the program that the theory does not contain
Known faults with examples: notes/theory.md, "Known faults of the current version", and known_faults.py on branch true-sampler.
- The exp output is tried only if more than half of the y are positive: a rule that looks at y.
- Two terms that the data cannot tell apart, or terms that add up to a third: refused (smallest singular value below 1e-5 of the largest). Terms without free numbers that differ only by a + b t count once, in the shortest form.
- Refused as numbers: a column that is not finite or above 1e12 at the start of a fit; a fit whose mean turns negative under Poisson noise or noise on ln y. The latter can hit an equation that has a proper fit.
- "Finite" is tested over the box between the smallest and largest value of every input in the data.
- Test for a = 0 (plain sum, not counts): fitted again without a; a is dropped if N/2 [ln(1 + N rss0 / y'y) - ln(1 + N rss / y'y)] <= 1/2 ln(1 + N), rss0 the squared error without a.
- Noise: if every y > 0 and the noise is not Poisson, normal noise and noise on ln y are both run, and the one with the larger sum of prior times evidence is kept.

## The program, term by term
| program | place in the theory | status |
|---|---|---|
| `bits`, table PRIOR | step 1, prices | exact |
| pointer to a part met before | step 1, one more spelling | exact |
| `nest` = 0 | step 1, reward for not nesting | exact |
| fraction in c * t, c + t | step 1, an eml number with a name | exact |
| free number in c * t, c + t: .42 bits + about 1/2 ln N | step 2 | price exact; density **missing** (3 above) |
| K + 1 bits; w = 1/2; exp 1/5 | step 3 | exact as prior; the odds plain : exp also hold the convention on a (2 above) |
| K! | step 4, the orders | exact for different terms without shared parts; else approximated by the sorted order; total finite [T], about .7 estimated |
| one tree per function | step 4 | approximated: the shortest form in the library of the current search stage; a longer one can stay (ln(sqrt x) for ln x, 3.5 nats) |
| "no term" scored twice, plain and exp | step 4 | **fault**: one function counted twice (17% of the found probability in reference case 1) |
| evidence, no inner number, normal noise on y (or on ln y with exp on top) | the rule, numbers averaged out | exact, given 1 and 2 above |
| evidence, else | the same | approximated (Laplace; BIC for counts) |
| a fit whose mean turns negative (counts, ln y noise, plain sum) gets probability 0 | - | **fault**: a valid fit can exist |
| all 4 starts of a free number end where the data do not fix it: the rule for terms that cannot be told apart gives probability 0 | - | **fault**: a regular optimum can exist (theory-check: 211 of 5,184 equations with a free number, none within 3 nats of the best) |
| shares on the scored equations | theorem 1 | exact on that set |
| never scored | theorem 2, m | unknown; holds all exp outputs when at most half of y is positive |
| reported equation | largest p(G given y), then numbers rounded on the same score | exact on the scored set |
| prediction by that equation | not the average over the posterior | choice; the median over equations was equal within noise (origin/predict-avg) |
| finite on the range | condition on the prior | allowed; applied late |
| a = 0?, choice of the noise model | - | outside |
| `dense`, class Linear | - | second hypothesis, outside |

## Another setting of the same theory: "adaptive" (NOT what the program does)
Only step 3 changes. Today two shares at the top are fixed at 1/2: "one more term" (h) and "a plain input" (w). Let both be unknown, every value in 0..1 equally likely, and average; draw the k plain inputs without repetition. Then

    p(G) = 1 / ((K+1)^2 (K+2))  *  1 / C(p, k)  *  (K-k)!  *  product of 2^-L(t) over the other terms  *  (4/5 or 1/5)

- 100 inputs, bits for 1, 2, 3, 100 plain terms: 10.2, 17.4, 23.6, 20 (4), against 9.6, 17.3, 24.3, 341 today. **[T]** No equation gets less than 4/9 of its present probability, .81 nats (8).
- With no other terms allowed this is class Linear's prior on sets, but for a factor 1 / (K + 1) (5).
- Theorem 4 then needs another coefficient prior: independent, variance min(1, r / K) of the noise on standardised terms (class Linear has r (N-1) / (N K): the same but for N-1), r averaged over .1 .. 30. For one term or uncorrelated terms its largest size equals today's prior; **for correlated terms it shifts scores by tens of nats at low noise** (6). So it is not a small change.
- Predict by averaging. With exp on top the average is infinite once the noise level is averaged too; the median exists (11).
- Toy, plain inputs only (60 inputs, 8 data sets per cell, `pure_2x2.py`, results/pure_2x2.txt), error / signal variance of the averages: 60 small effects, 100 rows: today .86, adaptive .28, all inputs shrunk .27; with 40 rows 1.05, .80, .68; 3 large effects, 100 rows: .010, .011, .31. Changing the prior on sets alone, or the coefficients alone, brings only part. With few rows the gain comes from very many medium-sized equations, which the present search does not collect. With 40 rows and 3 large effects the best single equation looked worse (.45 against .17, large scatter).
- Open: a few large AND many small effects have two sizes of coefficients, which this setting does not describe; when many inputs act the most probable equation is long. Not tested with other terms or on real data.
- Averaging over an unknown share of inputs is the multiplicity correction studied by Scott and Berger (Annals of Statistics 38, 2010, 2587-2619; only search extracts read).
