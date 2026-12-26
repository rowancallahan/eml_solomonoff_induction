# The theory on one page
**Object.** An equation is a network of one node, eml(x, y) = exp(x) - ln(y), with the inputs and 1 at the bottom. We never write such networks out. Parts of them are collapsed and get a name:
- a **word** is a named part: +, *, exp, ln, sine, square;
- a **term** t is a tree of words over the inputs: x3, x1 x2, sin(x2). An input alone is a *plain* term, every other term is *formed*;
- a **number** is a part without inputs. Numbers are not listed but integrated over a density.

An equation G is a set of K terms, k of them plain:  **mean of y = a + b_1 t_1 + .. + b_K t_K**, or exp of this sum (one more node on top).

**Prior.** Toss a coin: with probability h there is one more term, else stop. Each term is plain with probability w, else formed. Plain terms are drawn from the p inputs without repetition. A formed term t has probability 2^-L(t), L its length in bits: the prices of its words added up. The order of the terms does not count. So

    p(G) = (1 - h) h^K  *  C(K, k) w^k (1 - w)^(K - k)  *  1 / C(p, k)  *  (K - k)! * product of 2^-L(t) over the formed t
           how many        plain or formed                which inputs   which formed terms

times 4/5 for a plain sum or 1/5 for exp of the sum. All p(G) together sum to at most 1. 

**Coefficients.** Terms are standardised (mean 0, variance 1 on the data). Every b is normal with mean 0 and variance tau times the noise variance, tau = min(1, r / K): one coefficient is about as large as the noise, and K of them together carry a signal of at most r times the noise. r is unknown: .1, .3, 1, 3, 10 or 30, equally likely, averaged out. The intercept a is flat, the noise level s has density 1 / s. This works for any K, also with more terms than rows.

**Posterior.** p(G | y) = p(G) p(y | G) / (the same summed over all G). The evidence p(y | G) is the probability of the data with a, b and the noise level averaged out, not tuned.

**What is reported:** the most probable equation, i.e. the shortest description of the data: bits for G plus bits for y given G.
**What is predicted:** at a new point every equation gives a value, weighted by its posterior probability. We take the middle of these values (the weighted median). The equation is for reading, the median for predicting. With much data one equation holds all the weight and the two agree.

**What the program does.** It scores a finite set of equations and shares the probability among them. That is the closest possible answer on this set. It has two errors: equations never scored, and evidence that is a formula and not an integral when a number sits inside a term or exp is on top.

**Three choices are yours.**
1. **The words and their prices.** A cheap word says: people have met this pattern in nature before. Making words inside words dearer says: rather several separate terms than one nested one.
2. **What you know about the number of terms.** *Few*: h = w = 1/2 (today's program). *Unknown*: h and w may be anything between 0 and 1, all values equally likely, and are averaged out ("adaptive"; proposed, not built).
3. **The noise:** normal, normal on ln y, or counts.

**Few or unknown?** Bits for an equation of k plain terms, 100 inputs:

| k | 0 | 1 | 2 | 3 | 5 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|---|---|
| few | 1.0 | 9.6 | 17.3 | 24.3 | 37.2 | 65.0 | 146 | 201 |
| unknown | 1.0 | 10.2 | 17.4 | 23.6 | 34.1 | 54.5 | 99.5 | 20.0 |

Up to three plain terms the two priors agree within 1 bit. "Few" all but forbids that every input has a small effect; "unknown" allows it for 20 bits.
