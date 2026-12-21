# sampler-check: does graph-v2's custom chain sample its own posterior?

**Verdict.** On tiny graphs (≤ 2 roots, ≤ 2 op nodes in total, 8k–26k states), no move shows a detailed-balance error:
45 move × dataset tests, max |z| = 2.6, which is what 45 null tests give. The chain's frequencies agree with exact enumeration
within its Monte Carlo error. TV < 0.02 holds on 3 of 5 datasets. On `exp` (0.024) and `product` (0.073) it fails because of mixing and sample size, not bias:
on `product` even 23k i.i.d. exact draws give TV 0.038. The custom chain needs about 2× more draws than i.i.d. sampling for the same TV.
NumPyro DiscreteHMCGibbs on the same posterior does a little better per draw, but is 4–10× slower in wall time.
**Caveat that matters more than the sampler:** in `graph_eml.run` the target itself is not a function of the structure. A structure's lp is the
LM / Laplace fit from the constants of its *first visit*. The same structure refitted from the grid start differs by up to 6.5 nats
(`sin(c x)`: multimodal), and `exp(c x)` is a state (finite lp) or not depending on the start (see `order_effect_max_dlp`).
This harness fixes the target before the run. graph-v2 does not, so its chain samples a history-dependent target.
Fix for graph-v2: fit each structure from a fixed multi-start set (or keep the best lp over all starts seen and re-score), so lp(G) is well defined.

## Method (`sampler_check.py`, `tiny_numpyro.py`; `python sampler_check.py` -> `results/sampler_check.jsonl`, about 80 min on 4 cores)
- S = {top} × {multisets of ≤ 2 canonical trees, ≤ 2 op nodes in total}. The target is graph_eml's lp truncated to S. It is fitted for every state right after
  the pool is built, then never changes.
- exact: enumerate S with graph_eml. The same posterior from enumerating the NumPyro model agrees to TV 1e-14 on all 5 datasets.
- NumPyro model (≤ 60 lines, plate of 2 root slots): its prior is recomputed in JAX and equals graph_eml's on every state. Its evidence is a JAX closed form
  (g-prior) on the 2,910 constant-free normal/top-0 or lognormal/top-1 states, equal to graph_eml's LM/SVD value to < 1e-6.
  The rest (free constants, Poisson) uses graph_eml's Laplace value as a table.
- custom: `graph_eml.run`, 8 chains × 3000 sweeps, 2 temperatures, all 9 moves (6 graph_eml at fa6b1a6 + deep, deep2, factor from deep_moves.py).
- per move: 200k starts drawn from the exact posterior, one step of that move alone at β = 1. Detailed balance means #(x→y) ~ #(y→x), and conditional on
  their sum each count is Binomial(n, 1/2). We report the summed chi² as a z-score with exact conditional moments, plus the worst pair's binomial p.
  (The end-point TV check is reported too, but it is dominated by noise in the start sample, so the DB z is the test that has power.)

## Results
| data (noise, p) | states | top structure: exact / custom ± se / NumPyro ± se | TV custom | TV NumPyro | TV iid, same n as custom | s custom / NumPyro |
|---|---|---|---|---|---|---|
| linear (normal, 1) | 8372 | x1: .799 / .805 ± .003 / .799 ± .001 | **0.010** | 0.004 | 0.007 | 164 / 1248 |
| exp (normal, 1) | 8372 | exp-top x1: .807 / .791 ± .008 / .796 ± .003 | 0.024 | 0.014 | 0.010 | 175 / 635 |
| product (normal, 2) | 26012 | x1 + x2: .198 / .195 ± .005 / .198 ± .002 | 0.073 | 0.028 | 0.038 | 261 / 2838 |
| powerlaw (lognormal, 1) | 8372 | x1: .908 / .910 ± .002 / .914 ± .002 | **0.009** | 0.008 | 0.008 | 179 / 916 |
| counts (poisson, 1) | 8372 | x1: .884 / .880 ± .003 / .885 ± .002 | **0.014** | 0.006 | 0.009 | 194 / 907 |

Custom: 23k kept draws (8 chains). NumPyro: 60k (4 chains × 15k). Per-chain TVs and the 2nd/3rd structures are in the jsonl.

Detailed-balance z per move (moved fraction in brackets, product dataset; the others are similar):
informed 1.26 (.43), block −0.14 (.35), screen 0.70 (.67), indep −1.99 (.12), edit 1.48 (.02), wrap 1.08 (.16), deep 2.33 (.13), deep2 0.96 (.008), factor — (1 pair).
Across all datasets the worst pair has p ≥ 0.001 among 100–9000 pairs per test: nothing survives Bonferroni.
`factor` is almost never applicable on these data, so it is untested here. deep_moves' own `dbcheck` covers it by exact transition matrices.

## What this does not show
- Correctness on larger graphs. The pool, deep tables and Laplace fits are bigger there, and a bug that only fires there would be missed.
- That graph_eml's evidence formula is right (only its closed-form cases were cross-checked) or that the prior is Kraft-valid (notes/theory.md).
- Lean: `lean/EmlProofs/MHBalance.lean` proves (no sorry) detailed balance and stationarity of an MH kernel with a sub-stochastic proposal, mixtures,
  compositions, the coded acceptance = MH acceptance given the per-move `LqCorrect` obligation, and the tempering swap. Not proven: `LqCorrect` for any of the
  9 moves (needs Lean models of the proposals). That obligation is exactly what the detailed-balance test above checks numerically.
