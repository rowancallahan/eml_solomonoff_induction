# The theory behind the method (part A)

Labels: **[T]** theorem, **[A]** approximation, **[C]** choice. Numbers: `python check_theory.py` (8 s), or counted on the 1,291 reported equations of the stored grid (without the suite `real`).

## The whole theory
1. **Language [C].** An equation G is a set of trees over one node, eml(x, y) = exp(x) - ln(y). Mul, ln, sin .. are abbreviations with their own code word. Output: a + sum b_k tree_k, or exp of it.
2. **Prior.** p(G) = 2^-L(G), L = code length in bits.
3. **Evidence.** p(y | G): coefficients and noise integrated out (g-prior, g = N).
4. **Posterior.** p(G | y) = 2^-L(G) p(y | G) / p(y). The equation reported is the one with the smallest L(G) - log2 p(y | G): the shortest total description.
5. **Inference.** Score a set S of equations; give each its share within S. **[T]** Among all distributions q on S this one is closest to the posterior in KL(q || p), and
   KL = -log p(S | y) = the missing mass on a log scale,  log sum_S p(y, G) = log p(y) - KL.
   Proof: for q on S, KL(q || p) = KL(q || p(. | S, y)) - log p(S | y), and the first term is 0 only at the renormalised posterior.
   So a new equation only raises the bound. Peel, chains and polish only choose S; none can make the answer invalid. **Our method is the variational case with point masses; a sampler is the case where S is visited at random.** How large the missing mass is, this theory does not say.

## Does the prior sum to at most 1?
- **[T] For any prices.** If the shares 2^-price of the symbols at one node sum to at most 1, so do all trees: with m_d the sum over trees of depth d, m_0 = 0 and m_(d+1) = phi(m_d) <= phi(1) <= 1. K roots with share 2^-(K+1) then also sum to at most 1.
- Today: symbols sum to exactly 1. Trees sum to **.35** without pointers, at most **.92** with them (1.024 children per node: some trees never end). Less than 1 is allowed (Solomonoff's prior does the same) and cancels in the posterior. **Hidden choice:** each extra root pays for the gap, .66 bits at w = .5 beyond the printed prices (1.04 at .3, .36 at .7; 1.5 for the grammar alone). Normalised, the default prior says stop = .68, not .5, and 79% plain inputs, not 50%. No new entry is needed: `stop` and `w` already move these, and check_theory.py prints them for any w.
- **[T] w.** Today's rule equals the true mixture v * "a plain input" + (1 - v) * grammar with v = (w - W0) / (1 - W0). Default w = .5 is v = .435, not .5.
- Not claimed: Solomonoff's optimality. Our language has no loops, so it is not universal; and we take the shortest form of a function, not the sum over all its forms [C].

## Rules that do not follow from 1-5
| rule | status | proposal | effect |
|---|---|---|---|
| repeated trees: division by c! | **error [T]**: the c! equal modes of the constants cancel it | delete the term | + ln c!; 0 of 1,291 equations |
| start limit 1e12, none at the end | not needed [T]: the evidence does not change under a + b t | delete in the score, keep "finite" | not measured; expected rare |
| a pointer also counts unfinished parts | can't be decoded in order; still sums to <= 1 | count finished parts (one line moves) | at most 1.1 nats, 53 equations |
| K! times the price of the sorted order | [A] of the sum over orders | keep, state it | within 1 nat, 48 equations share parts |
| pointers between roots | [C] | keep: pointers inside one tree only would cost up to 17 nats | 48 equations |
| finite on the box | part of the prior, given X; [A] at fitted constants | keep, say so | none |
| intercept test | a second question about the reported equation [C] | keep outside | score error between -.69 and ln(1 + N)/2 - .69 nats [T] |
| free constants: 1/2 log N | [A] exact only for the linearised model, prior centred at the fit | keep, state the error | **-1.5 to +.8 nats** on 9 cases, no better with less noise |
| exp output, normal noise; Poisson | [C] formula of the linear case, or BIC | keep, say so | not measured |
| 4/5 : 1/5, 2^-(K+1), prices, w, g = N | [C] | move to the user's table | none |
| noise family with the largest sum | [C] | keep; show both shares. The families have improper priors on different scales, so their ratio is a convention | none on the equation |
| linear_only, "many small effects" | two other priors, not cases of this one (linear_only sums to 1) | keep apart, name them so | none |

## The user's prior, in one place
One table in model.py (`PRIOR`, class `Prior`); pass only what you change, the rest keeps today's value:

    fast(X, y, prior=dict(w=.3, exp_output=.1, stop=.5, free=3/4, rational=1/4, bits=dict(sin=8, mul=4.2)))

`bits` are full lengths; nothing is added behind the user's back (before, 2.12 bits per symbol were). x and pointer add log2 of the number of candidates. Checked at the start by assert: every length positive and finite; symbols sum to <= 1; free + rational <= 1; every share strictly between 0 and 1; no unknown entry. A table that passes is a valid prior, by the theorem above; one that fails stops and prints its sum. Making one symbol cheaper therefore means making others dearer. Not covered: `linear_only` has its own prior and ignores the table.

## Plan and marks (fixed now, nothing run)
1. Table and asserts, no other change. Mark: the scores of 300 stored graphs equal to 1e-9; 12 full fits without a time limit give the same equation and constants; 5 invalid tables stop.
2. The three repairs in a shorter model.py. Arms on the same 112 sets (every fifth seed of each block): the start limit deleted alone; all three together. Mark, against today's version, same host, 120 s: right terms at most 2 sets fewer; median ratio of squared errors at most 1.02; mean of the squared errors capped at 1 at most .01 worse, paired. Every changed answer with a column above 1e6 is listed with its error; more spikes or worse large misses: the limit stays, or moves to the END constants as a stated part of the prior. If a mark fails, only step 1 stays and the repairs are listed as known deviations.
3. Sensitivity, no mark: operator prices +1 and -1 bit, w = .3 and .7, same sets. Since the symbols already sum to 1, -1 bit alone is not a valid code; both changes are renormalised, which leaves operators .37 dearer and inputs .63 cheaper (+1), or operators .22 cheaper and inputs .78 dearer (-1).
