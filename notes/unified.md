# Unified graph model (graph_eml.py): results and verdict

Model: one MCMC over a funnel-shaped EML DAG (6+3 nodes, K<=kmax roots, grid constants, macro atoms for p<=4), Gaussian vs lognormal chosen by evidence,
constants freed only in a post-hoc refit of the top-6 structures. Recovery = MAP structure refit (constants free) to the noiseless target within each
suite's own tolerance, no refit term ~0 (same criterion as the specialised pipelines). Run: `./par.sh SUITE` (4 shards), results in results/unified_*.jsonl.

## Task 1: sanity (must-pass): 80/80
Linear p=3/5/10 sparse/dense, x~N(0,1) (negative values), and power laws (1 and 2 inputs), 10 seeds. Every run has no spurious term; asserts in bench_unified.py.
Linear comes out as `x1 + x2 + ...` under the Gaussian family, power laws under lognormal.
What was wrong: nothing in the model. The check compared term *sets*, and in 2 of 10 two-input power-law runs the model returned the sparser
`ln(x2/x1^3)` (= -2 x (1.5 ln x1 - 0.5 ln x2)), which is exactly the truth. The check is now function-level (refit equals truth, no more terms than the truth).

## Results
| suite | ours | specialised baseline |
|---|---|---|
| sanity | 80/80 | – |
| classic (40 eq x 6 runs) | **110/240** | macro grammar 211, pure-EML wide 125, SINDy 46, SINDy-PI 32, gplearn 31 |
| wide (18 targets x 6) | **76/108** | enumeration 92/108, gplearn 40 |
| autofe (7 truths x 3 seeds, p=5, N=1000, SNR 10) | 17/21 | – (bench_autofe.py written here; no baselines run yet) |
| single (bench.py, 19 targets) | 7/19 | – |
| ODE right-hand sides (5 systems, 8 equations) | 8/8 | – |
| deep (8 targets) | 3/8 | – |

Per equation: figures/unified_recovery.png.

## Failures and reasons
- **Constants are on a grid inside the chain** (1, 2, 3, .5, 1/3, 1.5, .2, 5); free constants appear only in the post-hoc refit of the 6 best visited structures.
  Anything needing a non-grid constant inside the structure is never proposed well: allometric 3.4 M^0.75, Arrhenius, Gaussian, half-life, logistic,
  Gompertz, Hill n=3, Monod, Michaelis-Menten (0/6 each). Pure-EML wide and the macro grammar fit constants during search and win there.
- **No log link with additive noise.** "lognormal" means log y with log-normal noise. Classic data has additive noise, so evidence prefers Gaussian
  (allometric: logZ gaussian -466 vs lognormal -560), and then `exp(c ln x)` has no grid representation. Not fixed.
- **Trig inside a ratio / sums of exponentials** (oscillator, damped, Bateman, Planck, relativistic): chain finds a numerical approximation
  (e.g. `ln(exp(cos x1) + c)`) or a cancelling pair, which the recovery check rejects. Michaelis-Menten once matched to 3e-9 only via a huge-constant limit (`ln(x+c)` with c -> inf); rejected.
- **single suite**: deeper T4/T5 trees (7-13 nodes) are beyond the 9-node graph; the sampler returns `ln(x)+x`-type shortcuts.
- autofe: all 3 `lin+exp` fail (`sqrt(x2)` instead of `exp(-x2)`), 1 gravity run adds a spurious `x5`.
- Lean (extract_lean.py on every exported model): see below.

## Lean certification
198 recovered models were exported to results/graph_models/*.json (ode/deep/single with sin, cos or non-compilable forms are not exportable; `to_lean_json` returns None).
**117/198 certified** (classic 68/100, wide 36/64, autofe 11/17, single 1/7, deep 1/3, ode 0/7). Of 81 failures, 77 carry 12+ digit decimal constants from
unsnapped floats (the generated tactic proof does not close the goal); the rest are the sin/cos or positivity cases. Not an inequality of equations: the
failed ones are still numerically recovered, just not certified.

## Verdict
No. As implemented, the single graph model does **not** beat the specialised pipelines: 110/240 vs 211/240 (macro grammar) and 125/240 (pure-EML wide) on classic,
76/108 vs 92/108 (enumeration) on wide. It wins only on what the others do not cover (sanity linear/GLM cases, p=5 autofe 17/21, ODE right-hand sides 8/8).
The gap is explained by the constants-on-a-grid design and missing log-link family above, not by the graph prior; fixing those is the next step.
Fixes required are in graph_eml.py (continuous constants marginalised, family set per run); I did not make them in this session.
