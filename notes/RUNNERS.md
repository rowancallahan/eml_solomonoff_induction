# Runner brief (shared by every workstream session)

Project: Bayesian symbolic regression over EML graphs. eml(x,y) = exp(x) - ln(y), leaves {1, x_j, i, small rationals, floats at
1/2 log2 N bits}. Prior 2^-bits (Solomonoff restricted to EML programs). ONE model (graph_eml.py): a funnel-shaped layered EML DAG
(wide early layers, narrowing to 1-3 roots), all-to-all + skip wiring, y = a + sum_k z_k b_k Re(root_k), b collapsed with a g-prior,
depth and width (IBP / stick-breaking) shrinkage. MCMC (gibbs / enumeration block moves / add-remove root / tempering) for small
graphs; svi_graph.py (NumPyro, plates, relaxed categoricals, gene dropout) for very wide inputs. It must contain as special cases:
one deep tree (a + b*root), a sparse sum of shallow trees, and GLMs. No feature library on top: the EML graph is what is pruned.

Must-pass: linear regression (p=3/5/10, sparse/dense, negative x) comes out as e - (c + sum w x); log-log / power laws come out
under the log link at depth 1-2; 10 seeds, no spurious features.

Code rules (owner's preferences, strict):
- Short code. No try/except, no error handling: fail fast and visibly. Use asserts for stringent checks.
- Plate notation in any NumPyro model. Model + forward under ~100 lines.
- Short notes, overall explanations. Report honestly: if our method loses to a baseline, say so plainly.

Setup: `pip install numpy scipy sympy jax numpyro pysindy gplearn autofeat statsmodels matplotlib pyoperon tabpfn chronos-forecasting`
(install only what your workstream needs). Set OMP/OPENBLAS/MKL threads to 1 and parallelise runs with processes.
Lean (only for exports): lean/ builds with `lake exe cache get && lake build`; `python extract_lean.py FILE.json` certifies that a
snapped graph equals its extracted equation (schema in extract_lean.py's docstring, examples in results/graph_models_examples/).

Git: work only on your assigned branch; commit results (jsonl, figures, notes) often and push. Do not edit files owned by another
workstream; if you need a fix in one, note it in your notes file. Final deliverable per workstream: results/*.jsonl, a figure,
and notes/<workstream>.md with a results table and plain verdict.

## Standing decisions (owner)
- Goal fixed: one EML graph model, one posterior, that matches or beats the specialized pipelines on every suite.
- Inference is free: any initialisation, screening, proposals or optimisation (SVI init, screened-library proposals, closed-form
  lognormal pre-scoring, warm starts) is allowed if the reported answer is a sample / MAP of the single-graph posterior
  (exact MH acceptance on the target evidence). Show it works numerically (truth outscores found answer; chains agree).
- Parsimonious model: the graph output IS the mean, mu = a + sum_k b_k root_k (an exp is just an EML node, eml(eta, 1) = e^eta).
  The noise term is SET by the user, not learned: posterior p(G | y, noise) ∝ 2^-bits(G) p(y | G, noise), noise in
  {Normal(mu, sigma), LogNormal(ln mu, sigma), ...}. To choose a noise term, run the model once per noise term and compare
  marginal likelihoods p(y | noise) (sum / estimate over graphs, or the MAP graph's evidence). Learning the noise is later work.
  Basic noise set: Normal, LogNormal, Poisson. Pick by the domain of y: integer counts -> Poisson; any y <= 0 -> Normal;
  positive continuous -> run both Normal and LogNormal and keep the higher marginal likelihood.
  Benchmarks may assume the right (or nearly right) noise term: report results with the generating noise, plus the domain-rule
  choice as a separate column.
  No separate link mechanism, no per-family pipelines.

## Success criteria (current scope: regression)
One parsimonious graph model that, on every regression suite (linear / sparse / interactions / p > n, classic physics-biology,
feature engineering, wide, single-variable, ODE/PDE right-hand sides):
1. recovers the symbolic equation (exact structure, snapped constants, Lean-certified extraction);
2. is accurate (test error vs baselines, incl. extrapolation);
3. has calibrated error bars (coverage of 90% / 95% intervals for constants and predictions, checked on simulations);
4. is fast (wall time reported next to every baseline);
5. stays parsimonious (posterior mass on the true structure; no spurious terms).
Later, not now: more noise terms (negative binomial, ...), learned noise, a generative model, a full causal graph.

## Review budget (owner, hard constraint)
- The owner hand-checks code. Everything needed to reproduce a headline result must be <= 500 lines of Python in total
  (model, scoring, benchmark driver, plot). The NumPyro model + forward is reviewed separately (~100 lines, plate notation).
- Shortest code wins over speed, generality or style. Magic numbers / constants at the top of a file are fine. No
  abstractions, no config systems, no defensive code, no formatting code.
- Plots: a minimal "ugly" plot (a few lines of matplotlib, no styling) that the owner checks, plus an optional separate fancy
  version that must show the same numbers.
- Inference: prefer NumPyro's built-in samplers (NUTS, DiscreteHMCGibbs / MixedHMC, enumeration) because they need no proof.
  A custom sampler needs its own correctness argument (later: a Lean definition); if one is used, it must be short, kept in one
  file, and validated numerically against a NumPyro run of the same model on small graphs.
- Write each workflow as a straight line a reader can follow top to bottom. Later this becomes a blog post.

## Holdout (frozen)
- Branch holdout / data/holdout/: frozen test set. Do not read, run on, or tune against it until the owner says so.

## Fable cap (owner, 2026-12-21)
At most 2 Fable sessions run at once. Active: graph-v2, deep-search. Paused queue (in order): calibration (structure-mass overconfidence), sampler-check (NumPyro vs custom chain, Lean detailed balance). Resume the next one when a slot frees.

## Goals restated by owner (2026-12-21, regression phase)
One EML graph posterior p(G | y, noise) ∝ 2^-bits(G) p(y | G, noise). The user chooses the noise family (Normal / LogNormal / Poisson, NB later); nothing else is user-tuned. Latent variables, generative and causal models come later.
Must be: (1) parsimonious, (2) fast, (3) easy to read and explain (short code, plain posterior), (4) theoretically clear and correct for the coefficients (exact MH, calibrated intervals), (5) more accurate than every math/SR baseline and than TabPFN, including extrapolation, (6) strong on basic and classic sparse regression and on biology and physics laws with odd ratios.
Framing: Solomonoff induction over EML programs up to a complexity bound. One operator generates everything: integers and rationals, e and π, i (complex EML), so sin/cos and other "tricks" are short EML programs, not extra primitives. Macros or named subgraphs are only a different reference machine with a fixed, pre-declared code (invariance theorem).
Fair comparison: run each baseline on the datasets from its own paper as well as ours.

## Contribution and claim (owner, 2026-12-21)
We operationalize EML into a universal, probabilistic symbolic regression package: one model, a 2^-bits prior over graphs built from a single base function, and a user-chosen likelihood family. The claims to test:
1. Beats the other symbolic regression methods (PySR/Operon, BMS, SISSO, gplearn, AI Feynman, SINDy) on their own benchmarks as well as ours.
2. More parsimonious: everything is built from one base function.
3. Probabilistic with clear theory: exact posterior, calibrated intervals.
4. Beats TabPFN, especially in extrapolation.
5. Matches the classic Bayesian special cases (spike-and-slab, SuSiE, g-prior BMA) on their home ground, and beats them when there are odd extra terms.
6. Fits what the original EML paper could not (noisy data, real constants), using the same theory plus Bayes.
Use case: most days you get back a linear regression, with confidence, and the model also picks up the few odd extra terms in the data.
Baselines: use the reference packages (pip/conda/GitHub), not reimplementations. A reimplementation is allowed only when the reference cannot be installed here, with the reason written down.
