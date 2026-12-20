# Bayesian symbolic regression over EML programs (truncated Solomonoff induction)

**Idea.** `eml(x,y) = exp(x) − ln(y)` plus the constant 1 generates the scientific-calculator elementary
functions (Odrzywołek, arXiv 2603.21852). So every formula is a binary tree of identical nodes, and a
prior that penalises tree size is a prior over program length in one fixed, complete language.
The posterior over trees is therefore **Solomonoff induction restricted to EML programs, truncated at depth D**.
Model: each input slot = subtree / x / 1, chosen by relaxed-Bernoulli gates. A stick-breaking prior
shrinks the expansion probability with depth. The likelihood is y ~ a + b·tree(x) + noise. Fit with NumPyro SVI
(AutoNormal), then snap gates to {0,1} and score each discrete tree exactly.

![summary](figures/summary.png)

**Results (simulated data: y = 1 + 2·standardised f(x) + N(0, 0.05²), 200 points, x ∈ [0.2, 2])**

| exact recovery (targets with a tree at depth ≤ D, 3 seeds) | D=2 | D=3 | D=4 |
|---|---|---|---|
| exact enumeration of the posterior (gold standard) | 16/18 | 22/24 | 28/30 |
| SVI + pooled exact scoring (`eml_svi.py`) | 16/18 | 22/24 | 28/30 |
| sampling the broad guide, no SVI steps (control) | 16/18 | 22/24 | 28/30 |
| paper's Adam + snap, JAX port, same tree space | 11/18 | 9/24 | 13/30 |

1. **The Bayesian posterior fixes the paper's main failure mode.** Exact enumeration is cheap up to D=4
   (2.1M canonical trees, ~25 s). Its MAP tree recovers every target except `exp(exp x)`. There, `exp(exp x) − ln x`
   fits equally well at this noise level and costs the same number of bits: a limit of the benchmark, not of the search.
2. **The relaxation isn't doing the work (panels A, D).** Sampling discrete trees and scoring them exactly
   matches SVI at D≤4. At D=5 (4·10¹² trees) no learned q (relaxed SVI, adaptive IS, REINFORCE) beats prior sampling
   at 1e6 trees. Mean-field per-gate posteriors can't represent trees whose bits only work together.
   The relaxed SVI is kept because you asked for it, but the honest default is **prior sampling + dedupe + exact scoring**.
3. **Posterior over functions, not trees (panel C).** Summing mass over trees that compute the same function
   (up to a + b·f) is the Solomonoff sum over programs. It moves exp(−x) from p=0.64 to p=0.94.
   Lean proves this quotient is well-defined. A numerical search found no duplicate functions up to depth 3;
   the first duplicates appear at depth 4.
4. **Lean 4 + Mathlib proofs, exact (no floats)** (`lean/`, table in `notes/lean_table.md`, 0 `sorry`):
   - **Functions:** exp, ln, e−x, 1/x, x−y, −x, x·y, x², x/y, x+y, −1, 2, i, sin, cos (with explicit branch-cut hypotheses).
   - **Families:** {a + b·T} equals linear regression for T = e − x, and likewise for exp, e^(−x), 1/x, ln, x².
   - **Rewrite rules:** 8 certified rules for the quotient.
   - **Caveat:** Mathlib sets log 0 = 0, so the paper's shortest −x, 1/x, x+y trees fail; longer valid ones are proved.

**Not done / caveats.**
- No true depth-5 tree was recovered by any method.
- Weighting families by their Lean identities is designed (separate layer) but not implemented.
- The core file is 134 lines, not ≤100.
- EML can't express everything: Carney, arXiv 2605.01636, characterises EML numbers, and roots of general quintics are not EML terms.

**Read in this order:**
- `eml_svi.py`: the model, SVI, snapping, exact scoring.
- `bench.py`: targets and recovery criterion.
- `notes/*.md`: literature, tuning log, baselines, D=5 experiment, Lean table.

Extended plots: `figures/`. Reproduce:
- `python bench.py 4`
- `python baselines.py enum 2 3 4`
- `python d5_report.py`
- `python make_figures.py`
