# MCMC over sums of EML trees vs enumeration vs SVI (`mcmc_eml.py`, `mcmc_bench.py`)

**Bottom line.**
- Enumeration wins: it has the best recovery at the lowest cost. A probabilistic sampler over the unbounded model works and is provably correct, but it is about 10x slower for the same recovery.
- SVI is the worst way to propose structures, at every noise level. More noise does not rescue it.
- The sequence-parallel MCMC paper does not apply to our discrete tree moves.

## 1. Why enumeration beat SVI

**What the literature says.**
- **Mean-field factorisation cannot express "both or neither".**
  - Carbonetto & Stephens (2012, *Bayesian Analysis* 7:73) studied spike-and-slab VB.
    - With correlated predictors it "tends to concentrate the posterior probability onto a single variable", and gets individual inclusion probabilities wrong.
    - In their r = 0.99 example it has two local optima, both wrong.
  - Ray & Szabó (2022, JASA; arXiv 1904.07150) prove optimal rates for mean-field spike-and-slab VB, but only under compatibility conditions on the design.
    - They note that the factorisation loses the information that "two coefficients are likely to be selected simultaneously or not at all".
    - CAVI is "highly sensitive to the updating order", with many poor local minima.
    - Their simulations with correlation 0.3–0.7 are fine, so correlation alone is not fatal.
  - Our library breaks the compatibility conditions badly: about 5k columns, many with |r| > 0.99.
  - Titsias & Lázaro-Gredilla (2011, NeurIPS) use the same per-feature factorisation of (w, s), so they inherit the same limit.
- **Mode-seeking KL.**
  - Reverse KL(q‖p) penalises q for putting mass where p has none (Minka 2005, "Divergence measures and message passing"; Turner & Sahani 2011).
  - On a multimodal posterior over sets, q locks onto one mode, typically the one reachable by greedy marginal gains, and reports it confidently.
- **Relaxed-gate gradients are biased for the discrete objective.**
  - The Concrete / Gumbel-sigmoid estimator (Maddison et al. 2017; Jang et al. 2017) optimises a smoothed objective whose optimum need not be a discrete optimum.
  - As temp → 0 the bias vanishes but the variance explodes. REBAR (Tucker et al. 2017) exists because of this bias.
- **The snapping gap.**
  - Gupta & LaGrow (arXiv 2604.23256) work on depth-3 EML trees.
  - 77% of runs reach soft loss < 0.01, but only 32% survive the one-hot snap.
  - They conclude that "representability is necessary but not sufficient". Our snapped-SVI pipeline has the same gate.
- **Epistasis: terms that help only jointly.**
  - Examples: ½mv² + mgh, Gm1m2(1/r2 − 1/r1), and a log-link power law with three factors.
  - Each term alone fits badly, so with the other gates off its gradient barely moves it. The joint optimum is never approached by coordinate-wise marginal improvement.
  - Exact scoring of the whole set is immune to this. That is the entire advantage of enumeration.

**Our data** (19 wide targets × 3 seeds, N = 300; noise sd = 1/5/20% of sd(f); `results/mcmc_noise_{enum,svi}.jsonl`):

| noise | enumeration | SVI proposals (`wide_eml.svi_sets`) | SVI misses that enumeration recovers | ...of which search failures |
|---|---|---|---|---|
| 1% | 48/57 | 31/57 | 17 | 17 |
| 5% | 46/57 | 30/57 | 16 | 16 |
| 20% | 39/57 | 28/57 | 11 | 11 |

A search failure means the enumeration's top score is higher than SVI's: the better set exists, but SVI never proposed it.

**Does SVI improve with more noise?**
- No. Its absolute recovery falls (31 → 30 → 28).
- The gap to enumeration narrows only because enumeration itself loses targets at 20%, where the truth stops being the MAP (posterior failures).
- At every noise level, 100% of SVI-only misses are search failures. A flatter posterior does not help mean-field q find a jointly-needed set.

**SVI used as a tool**, measured on the 7 MCMC targets:
- *As a prior constraint* (restrict exact search to the top-q columns): this is the `svi` method above. It gets 12–13/21, vs 15–18/21 for enumeration.
- *As an MCMC birth proposal*: 9–10/14 recovered, true-function mass 0.50–0.56.
  - The residual-correlation pool does better: 15/21 recovered, mass 0.59–0.65.
  - It also costs about 13 s of SVI set-up.
- *As MCMC initialisation*: 10/14, exactly the prior-move MCMC rate, at higher cost.

Verdict: no measurable use for SVI here.

## 2. The sampler (`mcmc_eml.py`, 177 lines)

**State:** a link function (identity or log) plus a set of distinct trees S.
- tree = leaf | eml(tree, tree)
- leaf = 1, x_j, or a weighted unit Π x_j^c_j (the same units as wide_eml, so the term spaces match).

**Prior.** There is no cap on depth or width.
- **Depth:** P(expand a node at depth d) = 0.6^(d+1). This is stick-breaking with fixed v, i.e. geometric decay.
- **Width:** a Poisson process, P(S) ∝ ρ^|S| Π p(T), with ρ = 1. This is the IBP marginal for one row.
- **Safety cap:** a cap of 30 on depth and on width is asserted. It never fired in any run.

**Likelihood:** a, b and σ² are integrated out under Zellner's g-prior (g = N), which gives a closed form in R².
- No dimension matching is needed for reversible jump.
- This is exact for the identity link. For the log link, R² comes from a Gauss-Newton fit, a Laplace-type approximation. **That is not exact; it is a caveat.**

**Moves:**
- birth/death;
- regenerate a subtree from the prior (net ratio L'/L · n(T)/n(T'); the multi-path terms cancel);
- grow/prune;
- leaf swap;
- link flip;
- optional data-driven birth q = ½ prior + ½ pool, where the pool is the wide_eml library weighted by a softmax of the residual-fit gain, or by fixed SVI weights. The proposal density enters the MH ratio exactly, including in reverse deaths.

**Parallel tempering:** β ∈ {1, .3, .1}.

**Posterior:** visit frequencies after 20% burn-in, pooled across 8 chains, merged by fitted values.

**Correctness check** (`python mcmc_bench.py priorcheck`, asserted): at β = 0 the chain must reproduce the prior restricted to valid states.

| | P(K=0) | P(K=1) | P(K=2) | P(K=3) | E[nodes] |
|---|---|---|---|---|---|
| MCMC | .468 | .362 | .133 | .031 | 2.43 |
| rejection sampling from the prior | .460 | .366 | .135 | .034 | 2.48 |

This checks every reversible-jump and grow/prune ratio together.

## 3. Results: 7 targets × 3 noise levels

Recovery of the top formula / top state, with refit to the noiseless target to 1e-8 (`bench_wide.close`).
- MCMC: 8 chains × 5 s each (`results/mcmc_runs_*.jsonl`).
- Enumeration and SVI: `wide_eml` with D = 3 for p = 1 and D = 2 otherwise.
- Mass is posterior mass on formulas whose structure is the truth. For enumeration and SVI this is summed over the top 10.

| target | noise | enum | SVI | MCMC prior moves | MCMC + residual pool | MCMC + SVI pool | MCMC SVI init | true-function mass: enum / SVI / prior / pool |
|---|---|---|---|---|---|---|---|---|
| x² | 1% | 3/3 | 2/3 | 3/3 | 3/3 | 2/2 | 2/2 | 1.00 / 0.67 / 0.94 / 0.94 |
| x² | 5% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.99 / 0.99 / 0.93 / 0.94 |
| x² | 20% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.92 / 0.97 / 0.88 / 0.85 |
| x·y | 1% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.98 / 1.00 / 0.89 / 0.96 |
| x·y | 5% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.96 / 0.99 / 0.79 / 0.95 |
| x·y | 20% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.92 / 0.97 / 0.74 / 0.91 |
| G m1m2/r² | 1% | 3/3 | 1/3 | 3/3 | 3/3 | 1/2 | 2/2 | 0.97 / 0.26 / 0.29 / 0.88 |
| G m1m2/r² | 5% | 3/3 | 1/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.96 / 0.32 / 0.32 / 0.88 |
| G m1m2/r² | 20% | 3/3 | 1/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.93 / 0.31 / 0.29 / 0.76 |
| ½mv² | 1% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.99 / 1.00 / 0.82 / 0.94 |
| ½mv² | 5% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.97 / 0.99 / 0.80 / 0.94 |
| ½mv² | 20% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.92 / 0.98 / 0.61 / 0.89 |
| Arrhenius | 1% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.83 / 0.95 / 0.87 / 0.86 |
| Arrhenius | 5% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.60 / 0.89 / 0.84 / 0.84 |
| Arrhenius | 20% | 3/3 | 3/3 | 3/3 | 3/3 | 2/2 | 2/2 | 0.43 / 0.62 / 0.70 / 0.64 |
| ½mv² + mgh | 1% | 3/3 | 0/3 | 0/3 | 0/3 | 0/2 | 0/2 | 1.00 / 0 / 0 / 0 |
| ½mv² + mgh | 5% | 1/3 | 0/3 | 0/3 | 0/3 | 0/2 | 0/2 | 0.30 / 0 / 0 / 0 |
| ½mv² + mgh | 20% | 0/3 | 0/3 | 0/3 | 0/3 | 0/2 | 0/2 | 0 / 0 / 0 / 0.06 |
| T4a (depth-4 tree, 7 nodes) | 1/5/20% | 0/9 | 0/9 | 0/9 | 0/9 | 0/6 | 0/6 | 0 everywhere |

**Totals, recovered at 1 / 5 / 20% noise, with median CPU-s:**
- enumeration: 18 / 16 / 15 of 21, 3.8 s
- SVI: 12 / 13 / 13 of 21, 31 s
- MCMC with prior moves: 15 / 15 / 15 of 21, 40 s
- MCMC + residual pool: 15 / 15 / 15 of 21, 40 s

**Equal compute** (CPU-seconds; MCMC is charged for its set-up plus 8 chains):
- At enumeration's 3.8 s, MCMC has nothing: 0/21. Eight chains need at least 4 CPU-s for a single post-burn-in sample.
- At SVI's 31 s:
  - prior moves: 14 / 13 / 14
  - residual pool: 15 / 15 / 15
  - Both match or beat SVI's 12 / 13 / 13.

The mass-vs-compute curves are in the figure, panel D.

**Failure analysis** (`mcmc_gap.py`, `results/mcmc_gap.jsonl`: log posterior of the true state minus the best state visited by one 20 s PT chain):
- **½mv² + mgh is a search failure.** The truth scores 22 / 17 / 3 nats higher than anything visited, at 1 / 5 / 20%.
  - It needs two specific two-variable units at once; the epistasis case again.
  - The residual pool does not fix it. Greedy residual matching proposes the best single unit, which is a different unit. Enumeration of all pairs gets it at 1%.
- **T4a is a posterior failure.** The chains find states 3–12 nats *better* than the true depth-4 tree.
  - Under P(expand) = 0.6^(d+1) a 7-node depth-4 tree is too expensive for N = 300.
  - Unbounded depth in the prior does not help when the prior itself prices the truth out. This is the same finding as T5c–f in `notes/d5_experiment.md`.

**Convergence diagnostic** (top function under all 8 chains vs its mass in chains 1–4 and 5–8):

| variant | groups agree on the top function | mean \|mass_A − mass_B\| |
|---|---|---|
| prior moves | 57% of runs | 0.12 |
| + residual pool | 79% | 0.13 |

- At about 500 sweeps per chain, mixing is **not** converged.
- Part of the disagreement is fragmentation: the same structure under the log link with free exponents vs the identity link with fixed exponents gives slightly different fitted values, hence different function keys. True-function mass sums over these keys; "top function" does not.

**Speed and scaling** (`results/mcmc_scaling.jsonl`, gravity at 5%, residual pool, quiet machine, 5 s per chain):

| chains | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| total sweeps | 1,232 | 3,240 | 6,796 | 12,751 | 25,820 |
| wall time | 5.1 s | 5.1 s | 5.1 s | 10.1 s | 20.1 s |

- Throughput is linear up to the 4 cores, about 330 sweeps/s/core. A sweep is 3 PT moves, so roughly 1 ms per MH step.
- That step is Python tree surgery plus one small least-squares (identity) or LM (log link) fit, memoised per (set, link).
- The residual pool costs up to 12x per sweep (a 1.6k-column matvec on every birth and death).
- The benchmark ran on a shared 4-core box under load of about 20 from other jobs. All absolute seconds above are inflated, roughly 2–5x, for every method.

## 4. When each method is the right tool

- **Exhaustive enumeration with exact scoring.**
  - Use it whenever the candidate terms fit in a finite library (≤ ~10⁴ columns) and the width is ≤ ~4.
  - Of the three, it is the fastest and best, and it handles epistasis (all pairs, then a beam).
  - This covers every classic physics law in the benchmark.
- **MCMC.**
  - Use it when you want a coherent posterior over an *unbounded* space (no library truncation), calibrated mass across links and representations, or a sampler for a model you cannot enumerate (deeper trees, more variables).
  - It is honest about uncertainty: mass drops with noise as it should.
  - It does not beat enumeration on recovery, and it needs more sweeps than we gave it to mix.
  - Best used warm-started from the enumeration's top sets, with the enumeration library as the birth pool.
  - Its value is in going beyond the library, not in replacing the library.
- **SVI.**
  - Not for structure search. Possibly as a screen when the library is far too big for pairwise enumeration (≫10⁵ columns). Even then, the residual-correlation pool did better at a fraction of the cost.
  - The mean-field relaxed-gate posterior is a poor probabilistic summary here: overconfident in one mode, as in Carbonetto & Stephens.

## 5. Sequence-parallel MCMC (Zoltowski, Wu, Gonzalez, Kozachkov & Linderman 2025, arXiv 2508.18413): does not apply

**What the method does.**
- It writes a chain s_t = f_t(s_{t−1}, ξ_t) as a fixed-point problem over the whole trajectory, with the randomness ξ fixed.
- It solves that with parallel Newton (DEER / quasi-DEER). This needs Jacobians ∂f_t/∂s of a fixed-dimensional real state.
- It covers reparameterised Gibbs, MALA and HMC.
- The MH accept step is handled with a stop-gradient surrogate. Convergence to the sequential trace is still guaranteed, but speed depends on the Jacobian approximation being informative.
- Reported gains are up to tens of times on GPU for long chains of continuous, smooth targets.

**Why it does not fit our sampler.**
- Our state is a variable-size set of trees (transdimensional and discrete). There is no fixed ℝ^D embedding, and the Jacobian of a discrete MH move is zero or undefined.
- With a zero Jacobian, DEER degenerates to Picard / Jacobi iteration, which propagates information one step per iteration: no better than sequential.
- A padded fixed-shape encoding (model.py's gated full binary tree) would give a fixed dimension. But it re-imposes a depth cap, and its relaxed gates reintroduce exactly the snapping and bias problems of section 1.

**The right parallel axis is many independent chains.** Each step costs one small least-squares solve, so chains are embarrassingly parallel, and we already get linear scaling to the core count.
- On a GPU, the realistic speed-up is batching the per-step fits across chains: a batched QR over K ≤ 4 columns.
- Python tree manipulation would have to move to an array encoding first.
- Our model is small, as the paper's best case assumes, but its parallelism is across the chain length, and that is the axis our discrete moves cannot use.

## Files and caveats
- **Files:**
  - `mcmc_eml.py`: the sampler.
  - `mcmc_bench.py`: benchmarks, prior check and scaling.
  - `mcmc_gap.py`: failure classification.
  - `make_mcmc_figure.py`: figure and tables.
  - `figures/mcmc_vs_enum_svi.png`.
  - `results/mcmc_{noise_enum,noise_svi,runs_prior,runs_dd,runs_svi_prop,runs_svi_init,scaling,gap,priorcheck}.jsonl`.
- **Caveats:**
  - Recovery for MCMC uses the most-visited function (by fitted values). Enumeration and SVI use the top-scored formula.
  - MCMC uses its own g-prior posterior; enumeration uses wide_eml's profiled score with rational snapping. Each method is scored against its own posterior.
  - SVI-based variants were run with 2 seeds, the others with 3.
  - MCMC chains were budgeted by wall time on a loaded machine, so sweep counts varied: median about 500 per chain.
  - mcmc_eml.py is 177 lines, not "short".
