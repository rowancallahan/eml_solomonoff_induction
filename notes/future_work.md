# Future work (deferred items agreed with the user)

**Status as of 2026-12-21.** In progress now:
- i as a leaf, plus complex weights (complex_eml.py).
- Rational snapping of fitted coefficients and exponents, with a bit cost (wide_eml.py).
- Float constants at ½·log2 N bits.
- Macro grammar = family-weighting layer (macro_eml.py).
- Coupled ODEs and PDEs (pde_ode.py).
- Depth bounds table (notes/depth_table.md, done).
Deferred: everything else below, notably making rationals the *only* constants, with a formal code length and a Kraft check.

## 1. Constant prior: rationals with a code length (agreed 2026-12-21)
- Constants are rationals p/q, plus named constants e, π, i. No free floats.
- Code length of p/q: an Elias-style integer code, about log2|p| + log2 q + 2·log2 log2 bits. A max-denominator / bit-budget knob sets how complex a rational is allowed.
- Each constant takes its cheapest description by fit + bits. Assert the Kraft inequality, Σ 2^-bits ≤ 1.
- With every code prefix-free, the prior is again 2^-(program bits + constant bits). That is strict Solomonoff restricted to EML programs, with no data-dependent ½·log N float cost.
- Justification to write up: i, π, e and the rationals are exact EML subtrees (i is depth 21, 2 is depth 8, −1 is depth 6), so a constant leaf is a collapsed subtree and only the encoding changes.

## 2. Search
- MCMC over unbounded depth and width (mcmc_eml.py). Needs better proposals: subtree moves drawn from the macro grammar, data-driven births, longer runs. Run many chains in parallel on a GPU. Sequence-parallel MCMC (Zoltowski et al., 2508.18413) does not apply, because our state is discrete and variable-size.
- SVI: drop it as the search engine. Remaining use is an amortized guide trained across many datasets, so new datasets get instant proposals.
- Subtree-swap MCMC for depth ≥ 5 (from the D5 experiment).
- GPU benchmark script: plain JAX code with jax[cuda]. Watch the float64 speed cost.

## 3. Operator and grammar
- Search for a better operator than EML: non-exponential asymptotics, no domain problems. Leads: the ternary no-constant operator in "Diversity of EML-type operators" (2609.11210), and the wishes in the original paper. Test: average minimal depth over our target suite, using the depth-4 atlas machinery.
- Family-weighting layer: clear table of family → prior weight (e.g. "all addition functions"), kept separate from the Solomonoff reference prior.
- Symmetry quotient via Lean: use proved rewrite rules (R1–R8) to make the prior an exact sum over programs that compute the same function. The function-level merge is currently numerical.
- Close the gap between the "≥5" numerical lower bounds and the Lean upper bounds: minimize the trees, and prove lower bounds in Lean.

## 4. Applications
- Biological data and circuits; link to the user's circuit variational autoencoder.
- Coupled ODEs at scale; ODEBench-style tests from new initial conditions.
- Broader regression: GLM families (done: Poisson, negbin, gamma, bernoulli). Next: make the plain-x and constant leaves cheaper, so the logistic and exp-decay misses go away.

## 5. Engineering
- Trim core files back toward ~100 lines (infer.py 163, wide_eml.py 188, mcmc_eml.py 177).
- PySR baseline once the Julia hosts are reachable.
- Push the branch once GitHub access is restored.

## 6. Added 2026-12-21
- **Macro costs by library learning (DreamCoder-style).** A macro's definition cost is its Lean-proved pure-EML expansion, paid once per corpus. Each use costs about log2(#macros). This keeps the prior Solomonoff over (library + program).
- **Wide data (RNA-seq, ~50K genes):**
  1. Screen with SVI (horseshoe or spike-and-slab over linear terms) or sure-independence screening.
  2. Exact search for special terms (ratios, interactions, library-size offset) on the top few hundred genes.
  3. NUTS or closed-form posterior on the final structure.
- **Baselines for auto feature engineering:** autofeat (Horn et al. 2019), SISSO (Ouyang et al. 2018), FFX (McConaghy 2011). This is the closest prior art for products, ratios and transforms followed by sparse selection.
- **Pruning:** not needed (merging duplicates saves 1.04–1.4×); the macro layer replaces it. Optional: drop overflowing subtrees (86% at depth 4) if pure depth 5 is ever needed.
- **NUTS priors:** too flat (99% coverage against a nominal 90%). Use weakly informative priors.
- **Genetic programming over the EML graph** (e.g. Operon-style GP on subgraphs of the full network). It could serve as a proposal or seeding mechanism inside the Bayesian model. The Bayesian graph model stays primary because its objective is explicit.

## 7. Uncertainty reporting (after the benchmark, if it looks good)
- **Inner constants:** posterior uncertainty on every constant, not only output coefficients. That covers rationals, i-weights, ω, K and exponents (NUTS or Laplace given the structure). For snapped rationals, report the posterior over candidate rationals, e.g. P(exponent = 2) = 0.97 vs float 1.98 ± 0.02.
- **Structure uncertainty, shown to users as a short list of equations,** not the raw graph posterior:
  - the top-k distinct functions after function-level merge, each with its posterior probability, e.g. "62%: V·S/(K+S); 35%: V·S/(K+S+S²/Ki)";
  - a credible set: the smallest set of equations reaching 90% mass;
  - per-term inclusion probabilities ("x1·x2 appears in 98% of posterior mass");
  - Bayesian model averaging for predictions, with predictive intervals.
- **Figure:** the data with each top equation's fit overlaid, line weight proportional to probability.
- **Lean for the estimates themselves.** Currently proved: graph class containment, and that each snapped graph equals its extracted equation. Not proved: that the fitted coefficients and intervals are correct. Options, easiest first:
  1. A general theorem that a solution of the normal equations minimizes squared error.
  2. Per-fit certificates: data loaded as exact rationals, Lean checks that the reported β satisfies the normal equations (exactly or within a tolerance).
  3. Correctness of the conjugate Gaussian posterior formula, so the ± intervals are the right posterior given the model.
- **Agreed Lean targets for fits (after the benchmark):**
  1. *Least squares for a fixed graph.* For a snapped graph with linear output, the computed (a, b) is the least-squares minimizer: a general theorem (normal equations ⇒ global minimum) plus a per-fit certificate (data as rationals, exact check). For GLM families, the IRLS fixed point satisfies the score equations, giving the MLE when the likelihood is concave (canonical links).
  2. *GLMs fall out.*
     - Representability is proved (Graph.lean: glm_contained, logLink_glm_contained).
     - Selection: a deterministic finite-N inequality. The true structure's log evidence exceeds a competitor's whenever its fit gain beats the bits + ½k·log N penalty.
     - Asymptotic consistency (posterior mass on the true structure → 1) under identifiability, per known g-prior / BIC results (Fernández, Ley & Steel 2001; Schwarz 1978). Proving this in Lean is hard; cite it, and prove the finite-N inequality.

## Custom sampler (later)
- Write a dedicated sampler for the graph model (informed single-slot Gibbs, block subtree resampling, add/delete/swap with cached
  XtX / Xty, tempering) as compiled code. Candidate: Lean 4 (compiles to C; same language as the proofs, so the discrete structure and
  the exact-evaluation side can share definitions). Alternatives for comparison: JAX / Numba / C.
- Correctness: a full equivalence proof is hard; instead test numerically against the NumPyro / Python reference on small graphs:
  same stationary distribution (exact enumeration where feasible, else posterior inclusion probabilities and top-k structure
  frequencies across long runs), R-hat / ESS per second, and Kolmogorov-Smirnov on coefficient marginals.
- Possible partial proofs: detailed balance of each move kernel w.r.t. the 2^-bits prior times the (abstract, real-valued) evidence,
  stated over pure functions, not floats.

## Polishing phase (after the single graph model works on every suite)
1. Faster inference (profile; cheaper evidence, better proposals, warm starts), within the review budget.
2. Larger held-out test set, generated fresh and only run once at the end (new seeds, new equations not used for tuning:
   e.g. a further Feynman / SRBench / biology subset), to check we are not overfitting the benchmark.
3. Brainstorm missing comparison methods (e.g. PySR via a reachable Julia host, AI Feynman, DSR / uDSR, NeSymReS / E2E
   transformers, SINDy variants, Bayesian variable selection packages, GAMs / EBMs for regression).
4. Short literature read on what the combination (exact formula + calibrated posterior + universal approximation) buys over
   each line of prior work; feeds the blog post.

## Speed (owner, 2026-12-21; later)
- First, speed up inference at the same quality: same posterior, cheaper moves and scoring, warm starts, fewer redundant proposals, vectorised lstsq, early stopping on chain agreement.
- Optional "fast mode" for mostly-linear data: start with the linear/interaction sampler (graph-linear) and only expand to deeper EML subgraphs when the evidence justifies it. If it also biases toward simpler or linear equations, that is a different prior and must be declared as a separate named prior with fixed codes, never mixed into the headline numbers silently.
- Owner's preference: adaptive depth with early stopping. Start shallow (linear + pairwise), go deeper only on evidence, and stop when chains agree. This gets both spike-and-slab speed on simple data and full depth on hard data. Assigned to deep-search, branch fast-path.
