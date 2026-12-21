# One graph, one posterior: can the pipeline's outputs be explained by a single graph model?

Short answer. Yes, the macro pipeline is one prior over EML graphs and one posterior, and it can be made exact. But
"strong regularisation against interaction between terms" is a correct description of it, not the reason it beats
graph_eml.py. On three targets checked, the graph MCMC did not fail to search: under graph_eml's own score the true law
is *less* probable than what the chain returned. The two models differ in likelihood and in what is collapsed.
Code: `single_graph_check.py`, output `results/single_graph_check.jsonl`.

## 1. Model (the pipeline as one prior over graphs)

A graph is G = (l, S): a link l in {id, log} and a *set* S of K terms, each a tree T_k with constants th_k.

    eta(x) = a + sum_{k in S} b_k T_k(x; th_k)        y_i ~ N( l^-1(eta(x_i)), sigma^2 )
    p(G)   = p(l) * prod_{T in Lib} pi_T^[T in S] (1 - pi_T)^[T not in S],   pi_T = rho 2^-bits(T) / sum_T' 2^-bits(T')
    p(y | G) = int p(y | G, a, b, th, sigma) dprior  ~=  -N/2 ln(RSS_hat / N) - d/2 ln N - ln2 * rat_bits(snapped)

- S is a Poisson(rho = 1) process on canonical trees with intensity 2^-bits: K ~ Poisson(1), terms i.i.d. from 2^-bits.
- Collapsed: a, b, sigma and the inner constants th, by Laplace with a unit-information prior (d = number of free reals;
  this is the g-prior with g = N up to O(1)). A constant is either a real (1/2 ln N nats) or a small rational (rat_bits).
- As an EML graph: K disjoint subtrees (every macro has a certified EML expansion) under one additive output node,
  plus one optional exp node on top (log link = eml(eta, 1)). No node is shared between terms and no term feeds another.
  Mass sits on forests: depth <= 2 macro trees, wrapped by id, ln, ln(. + c), at most 4 terms, at most 2 constants each.
- Lib is deduplicated up to a + c T by fingerprint, cheapest tree kept. That is the symmetry quotient: the prior is
  over function classes modulo the affine map the output layer absorbs, not over syntax.

This is a sub-prior of graph_eml.py in support only (the library enters graph_eml as atoms, K roots on atoms = S).
It is not a special case of graph_eml's model:

| | pipeline | graph_eml.py |
|---|---|---|
| log response | log **link**: Gaussian noise on y, mean exp(eta) | lognormal **family**: Gaussian noise on ln y |
| b inside exp | real, collapsed | not available in the Gaussian family; needs a node with a constant from 8 grid values |
| inner constants | continuous, optimised and charged for every candidate | grid values while sampling; freed only for the final top 6 |
| terms | a set, one per structure | ordered list, duplicates allowed (`ln(x+c) + ln(x+c)`) |
| term price | bits(T) + wrapper, relative to the library | root pointer: leaf 1 + log2 p bits, atom or node 3 + bits |
| composition | none beyond depth 2 | node = op + 2 pointers + root pointer, about 20-30 bits |

## 2. What the pipeline's inference computes

Each reported score is the unnormalised log posterior s(G) = ln p(y | G) + ln p(G) of that graph (Laplace). The screen
only chooses the candidate set C(y). So: odds between any two reported graphs are posterior odds; the reported mass is
p(G | y, G in C(y)), an upper bound on p(G | y) with factor p(C | y) unknown; the MAP is right iff it is in C. It is a
deterministic search with exact scoring, not a sampler, and it gives no estimate of the mass it missed.

To make it exact: use the screen as a proposal, which may depend on y freely. Independence proposal
q(G) = (1 - eps) exp(s~(G)) / Z_C on C + eps * prior, accepted with min{1, pi(G') q(G) / (pi(G) q(G'))}, mixed with local
moves. The eps prior component is required: with q supported on C only, a state outside C can never be left by this
kernel. Time spent outside C then estimates 1 - p(C | y). Report masses from the exact scores of visited graphs and
compare with visit frequencies: they agree iff the chain mixed.

## 3. Why the graph MCMC fails: it is the score, not the search

Noise 1%, seed 0. lm = graph_eml's log posterior (nats), constants freed as in bench_unified.fit. "restart" = fraction
of 20 sweeps a chain started at the exact truth graph stays there. Last column: truth minus MCMC answer under the
pipeline's score.

| target | MCMC answer, lm (log prior) | truth, lognormal family | truth, exact Gaussian graph, lm (log prior) | restart | truth + log link, graph_eml pricing | pipeline |
|---|---|---|---|---|---|---|
| 3.4 M^0.75 | sqrt(x) + x: -467.3 (-4.6) | ln x: -560.8 | sqrt(x sqrt x): -477.0 (-19.5) | 0.25 | -460.9 | +22.4 |
| 2S/(0.5+S) | ln(x+c) + ln(x+c'): 657.1 (-10.8) | ln(1/x+c): 569.2 | 1/(x + 1/2): 653.6 (-17.4) | 0.80 | 660.6 | +7.8 |
| 5 exp(-4/T) | ln(x^3 + c): 511.7 (-8.2) | 1/x: 412.4 | 1/eml(4/x, 1): 493.3 (-29.3) | 0.25 | 519.2 | +18.5 |

- In all three the truth scores below the chain's answer (best truth encoding: by 9.7, 3.5, 14.3 nats) and a chain started at the truth
  leaves it. The sampler found a better state of its own target. Not a search failure.
- The true graph fits better (log evidence +5.2, +3.1, +2.7) but costs 7-21 nats more prior, because without a log link
  a power law or exponential needs an internal node. A near-fit by two cheap roots wins.
- The lognormal family loses 88-99 nats: the benchmark noise is additive, so noise on ln y is the wrong likelihood.
- Adding the log link alone, with graph_eml's own prices, puts the truth on top in all three (+6.4, +3.5, +7.5).
- The two priors rank the truth oppositely. Across the suite: 163 of the pipeline's 211 recoveries use the log link;
  graph_eml recovers 74 of those 163 (45%) and 36 of the 48 identity-link ones (75%). 116 of its 130 failures have no
  internal node at all. The move ablation is flat (18-22 of 48 whatever moves are removed), as expected if the target,
  not the sampler, is wrong.
- `ln(x+c) - ln(x+c')` with coefficients +-1915 is a finite difference of ln(x+c) in c, i.e. 1/(x+c): the truth, built
  from two grid neighbours. The g-prior is invariant to collinearity, so it is free.

Limits: 3 targets, 1 seed, 1 noise level, all p = 1. My hand-built truth graphs may not be the cheapest encodings.
The deep targets (Planck, relativistic, competitive inhibition) were not checked and may be real search failures.

## 4. Proposed path

Prior. Keep section 1 and add composition with an explicit price:

    log2 p(G) = - sum_k bits(T_k) - lambda * E(G) + log2 p(l) + log2 Poisson(K; rho),      E = number of cross-term edges

A cross-term edge is a leaf of one term replaced by a pointer to another term's node (sharing or feeding).
lambda = infinity is the pipeline; finite lambda gives DAGs. Learn it as an inclusion probability
r = 2^-lambda ~ Beta(1, M), integrated out (the beta-binomial of linreg_mcmc.py), M = number of possible edges, so the
penalty grows with the number of places an edge could go.

Is that the right lever? Only partly. It is the right knob for going deeper than the library without flooding the
posterior. It is not what is missing: graph_eml already charges 20-30 bits per internal node, and that charge is what
buries the truth above. More regularisation against interaction would make graph_eml worse. What is needed first:

1. Log link as a link (exp output node over the collapsed linear layer), next to the lognormal family, chosen by
   evidence. Same for any node: its input is a sparse real-weighted sum (wide_eml's unit exp(sum c_j ln x_j)).
2. Constants are parameters of a structure, marginalised by Laplace for every visited structure and cached, so the
   target depends on structure only. No grid atoms, so no finite-difference pairs.
3. Canonical state: terms are a set; one tree per affine class; commutative arguments sorted; no dead nodes (variable
   dimension instead of a fixed template); reject term sets whose Gram determinant is near 0.
4. b_k ~ N(0, tau^2 var(y) / var(T_k)) independent instead of the g-prior, so cancelling pairs pay.

Sampler. State (l, S, edges). Moves: informed add / delete / swap of a term on residual correlation (linreg_mcmc.py,
solved 50 of 1000); the screened independence proposal of section 2; link flip; compose / decompose one edge (paying
lambda); parallel tempering. A compiled sampler is not warranted yet: the check and the ablation say the target is
wrong, and the cost per step is batched linear algebra plus the constant fits. Revisit only if, after 1-4, chains
disagree while the truth scores highest.

Test of the path: rerun the section 3 table after each of 1-4. Success is truth on top under the graph's own score
for all 211 pipeline recoveries; only then does sampler work matter.

## 5. Risks

- Laplace for the log link and nonlinear constants is an approximation, not the closed-form evidence graph_eml has
  now; it is poor for multimodal constants (frequencies).
- The macro bits are chosen, and the posterior is conditional on them. The affine dedup is numerical and depends on
  the data box.
- The log link wins here because the benchmark noise is additive. Multiplicative data would favour the lognormal
  family. Keep both.
- With a screened proposal the chain is valid but can still miss a truth outside C that local moves cannot reach; the
  missed mass estimate is then a lower bound.
- The section 3 evidence is three easy p = 1 targets. The claim "score, not search" is shown there, not for the suite.
