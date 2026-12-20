# D=5: does a learned discrete q beat sampling at equal exactly-scored-tree budget? (vi_discrete.py)
Every method proposes hard trees. They are canonicalized and each distinct tree is scored once, exactly
(eml_svi.posterior score: profiled Gaussian evidence + 2^-live-bits prior). Answer = best-scored tree so far.
Budget = distinct trees scored. Data/recovery test = bench (N=200, noise .05). Single-thread CPU per run.
- A prior: stick-breaking prior (v~Beta(1,1)). A' broad: eml_svi init guide (loc~U(-2,2), sd 2, 50 draws/guide).
- B svi: eml_svi.fit defaults + posterior; restarts 1/8/64 give ~0.7k/2.6k/15k distinct trees (SVI steps not counted).
- C cem: adaptive IS. q = per-position Bernoulli, used only on live slots (a branching process, so child gates
  are conditioned on the parent being expanded). Batch 250 + 10% defensive q0. Self-normalized weights, tempered
  likelihood beta raised adaptively (ESS >= 30%) up to 1. Weighted MLE (forward KL) step, smoothing .1.
- D reinforce: same q, discrete ELBO (reverse KL), leave-one-out baseline, Adam lr .02. Draws capped at 20x the budget. Hyperparameters picked on T4c/T5a seeds 0,1 at 1e4 (mild tuning). Targets: T4a-c, T5a/b (hard), plus new random T5c-f (9-13 nodes, appended to bench.TARGETS), seeds 0-2.
**T5c-f turned out unusable for recovery.** For every method, a 5-node tree beats the true tree by 4-17 nats.
The extra subtrees are below noise next to exp(exp(.)) terms, so the Occam prior wins. All methods find a tree
that scores >= the truth within 1e3-1e4 trees, so these targets test the posterior, not search. Ignored below.
**Hard set at D=5** (15 runs/method). gap = log post(true tree) - log post(best found); 0 = truth found.
| method | 1e3: med gap | 1e4: med gap | 1e5: med gap | recovered / found>=true @1e5 |
|---|---|---|---|---|
| A prior | 428 | 288 | 251 | 1/15, 1/15 |
| A' broad | 416 | 294 | 200 | 0/15 |
| B relaxed SVI (0.7k/2.6k/15k trees) | 452 | 357 | 254 (at 15k) | 0/15 |
| C adaptive IS, fwd KL | 451 | 226 | **101** (83k distinct) | 1/15, 1/15 |
| D REINFORCE, rev KL | 306 | 242 | 242 (27k distinct: q collapses) | 0/15 |
Paired at 1e5 (win = gap smaller by > 1 nat): C beats A 11-3, A' 9-3, D 12-0. D is best at 1e3 but stops exploring. SVI is no better than sampling per tree scored, and costs more.
**Bigger budget, seed 0, 1e6 distinct trees** (`vi_discrete.evaluate(m, name, 5, 0, max_unique=10**6)`; d5_big1e6_*; D=6 files d5_D6_*):
| target | A prior @1e5 -> @1e6 | C cem @1e5 -> @1e6 (C is draw-capped at ~4.9e5 distinct: q collapsed) |
|---|---|---|
| T4a / T4b / T4c | 5.4 / 278 / 166 -> **0 / 0 / 0 (all recovered)** | 5.4 / 36 / 42 -> 5.4 / 36 / 42 (stuck) |
| T5a | 214 -> 21 | 207 -> 102 |
| T5b | 254 -> 149 | 171 -> 159 |
C's lower gap at 1e5 is a fast-converging local mode, not progress toward the truth. After 1e5 trees, C stops
improving on the T4 targets. Meanwhile prior sampling finds all three true trees by 1e6. Those trees have depth
4, and the stick-breaking prior puts most of its mass on shallow trees, so prior sampling behaves like a
randomized enumeration of the D<=4 space in Occam order. No method found a true depth-5 tree (T5a/b) at 1e6.
**D=6** (seed 0, hard set, 1e5): median gap prior 227, broad 129, cem 149, reinforce 266. Nobody recovers
anything (T4a: everyone stalls at the same 5.4-nat near-miss). Learned q gives no consistent gain over broad.
## Conclusion
- No learned variational distribution over discrete trees beats prior sampling in the regime that matters,
  recovering the true function. C (forward-KL adaptive IS, no relaxation gap) does reach good-but-wrong trees
  faster: 2.5x smaller median gap at 1e5, 11-3 paired vs prior. But it collapses onto those trees and is
  overtaken by plain prior sampling at 1e6 (3/3 T4 recovered vs 0/3). REINFORCE collapses earlier still.
  Relaxed SVI (B) is dominated per tree scored, which agrees with the tuning log.
- A position-wise Bernoulli q cannot represent the posterior. Good trees are not built from good
  per-slot marginals: a near-miss and the truth differ in many correlated bits. Learning q only sharpens the
  wrong mode.
- **Default: sample from the prior (or the prior mixed with the broad guide), dedupe canonically, and score
  exactly**, with as many trees as the budget allows (~1.3 ms/tree single-thread at D=5; 1e6 in ~20 min).
  Use C only as an anytime heuristic for a good fit under a tight budget (1e4-1e5), always mixed with prior draws.
- Next steps: a proposal that is structured like the posterior (subtree-level moves, MCMC over trees,
  grammar-based enumeration in prior order), and quotienting by function equivalence, so that the budget
  goes to distinct functions rather than distinct trees.
