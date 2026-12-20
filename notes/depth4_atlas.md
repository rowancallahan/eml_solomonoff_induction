# Depth-4 atlas: what depth <= 4 pure-EML trees (and sums of them) can do

Script: `depth4_atlas.py` (`python depth4_atlas.py 1`, `... 2`, `... cplx`, `... plot`). Results: `results/atlas_single_{1,2}v.jsonl`
(best single tree per target and depth), `results/atlas_width_{1,2}v.jsonl` (sums of K trees), `results/atlas_complex_check_1v.jsonl`.
Figures: `figures/atlas_error_vs_depth.png`, `figures/atlas_width.png`. Lean: `lean/EmlProofs/Atlas.lean`.

## Method
- **Domains:** one variable, x in [0.2, 2], with 200 grid points for the fit. Two variables, (x, y) in [0.5, 3]², on a 12×12 grid. Leaves are {1, x} or {1, x, y}. Arithmetic is complex128 with the principal log, as in `eml_svi.py`.
- **Model:** y ≈ a + b·T, with a and b fitted by least squares.
- **Error measure:** relative RMS = RMS(residual)/sd(f). Relative max = max|residual|/sd(f).
- **Verification:** every reported best tree was refitted and re-scored with **mpmath at 50 digits**, on 400 points (one variable) or 30×30 points (two variables). "Exact" means a 50-digit relative RMS below 1e-25. The exact ones come out at about 1e-50.
- **Separable trick, which makes depth 4 exhaustive:**
  - A depth-d tree is T = exp(A) − ln(B), with A and B drawn from S_{d−1} = all trees of depth ≤ d−1.
  - So every inner product with T splits into a part from A and a part from B.
  - Scoring all |S_{d−1}|² trees against a residual therefore costs one GEMM, exp(S)·ln(S)ᵀ, plus elementwise work. No tree is ever materialized.
  - **Tree counts:** depth 4 has 2,090,916 trees in one variable (scan 1.3 s) and **467,078,544** trees in two variables (scan 8.4 s for all 8 targets).
  - **Both depth-4 enumerations are exhaustive. Nothing is sampled.**
- **Restriction:** only real-valued trees are scanned. exp(A) and ln(B) must be real and finite on the grid, with |exp(A)| ≤ 1e100. Subtrees inside A and B may be complex.
  - One variable: a brute-force pass over **all** 2,090,916 depth-4 trees, complex ones included and with complex a and b, gives the same best errors for 16 of 17 targets. The exception is cos x: 5.317e-3 against 5.320e-3. So the restriction costs nothing there.
  - Two variables: 29.3M of the 467M trees pass the restriction. The complex ones were **not** brute-forced.
- **Width search:** y ≈ a + Σ_k b_k T_k, with greedy forward selection (OMP). Each greedy step is itself exhaustive over every candidate tree, using the same separable scan.
  - K = 1 is exhaustive at every depth.
  - **K = 2 is exact best-subset at depth ≤ 3**, over the deduplicated library (pairs of 1-var trees, and of 2-var trees up to 21,609).
  - K ≥ 3 at every depth, and K ≥ 2 at depth 4, are greedy, warm-started from the depth-3 solution. So they are upper bounds, not optima. In two cases (1/x² and x²+y² at K = 5) the depth-≤2 greedy path beats the depth-≤3 one.
  - Log link: log f ≈ a + Σ b_k T_k, for positive f. Its error is reported in the original space.
  - Width errors are float, on the grid, with no mpmath check.

## Table
How to read the columns:
- **"exact"** = smallest depth with an exact a + b·T.
- **Width K for < 1e-6** = the smallest K that reaches relative RMS < 1e-6, for depth ≤ 2 / ≤ 3 / ≤ 4. ">5" means not reached with K ≤ 5.
- **Lean** = the theorem that proves the exact identity.

| target | exact at depth? | best depth-4 rel. RMS (rel. max) | best formula (smallest exact, else best depth-4) | width K for <1e-6, identity link | same, log link | Lean |
|---|---|---|---|---|---|---|
| x | d=2 | exact (1e-51) | `1x1EE` = e − x | 1/1/1 | 1/1/1 | `e_sub_real` |
| x² | no | 1.0e-2 (4.1e-2) | `xxx1EE1xEEE` = x − ln(1 − e^{x−e^x} ln(e − ln x)) | >5 (K=5, d4: 4.7e-5) | **1** (2e − 2·eml(1,x)) | `rpow_loglink` |
| x³ | no | 6.1e-3 (1.6e-2) | `111EE11Ex1EEEx1Exx1EEEE` | >5 (3.8e-5) | **1** | `rpow_loglink` |
| √x | no | 2.8e-3 (7.3e-3) | `111ExEE11xEE11xEEEE` | >5 (1.3e-6) | **1** | `rpow_loglink` |
| 1/x | d=2 | exact | `1xE1E` = e^e / x | 1/1/1 | 1 | `ee_div` |
| 1/x² | no | 6.5e-2 (5.4e-1) | `1xxxEEExx1E11EEEE` | >5 (1.4e-3) | **1** | `rpow_loglink` |
| exp(x) | d=1 | exact | `x1E` = e^x | 1 | 1 | `eml_x_one` |
| exp(−x) | d=3 | exact | `1x1EE1E` = e^{e−x} | >5/1/1 | 1 | `ee_mul_exp_neg` |
| ln x | d=1 | exact | `1xE` = e − ln x | 1 | – | `log_eq_depth1` |
| x ln x | no | 1.2e-2 (2.9e-2) | `111ExxEEE11E11xEEEE` | >5 (2.3e-5) | – | – (numerical) |
| sin x | no | 4.8e-2 (1.9e-1) | `1x1Ex1EEE11Ex1E1xEEEE` | >5 (7.9e-5) | >5 | – |
| cos x | no | 5.3e-3 (2.3e-2) | `11E11EE11E11EExx1EEEE` = C − ln(C' − ln(e^x − x)) | >5 (5.3e-5) | – | – |
| exp(−x²) | no | 2.1e-2 (5.0e-2) | `11xE1xEEExxx1EEEE` | >5 (1.1e-4) | >5 (but log y = −x² is the x² row) | – |
| logistic | no | 1.2e-2 (6.0e-2) | `xx1Ex1EEE11E1xEExxxEEEE` | >5 (1.0e-4) | >5 | – |
| tanh x | no | 1.2e-2 (4.5e-2) | `1x1EE1x1EE11EEE` = x + e^{e−x} − ln(1 − e^{x−e}) − e | >5 (1.1e-4) | >5 | – |
| \|x\| | d=2 (= x on the domain) | exact | `1x1EE` | 1 | – | `abs_eq_depth2` |
| x/(1+x) | no | 7.7e-3 (2.1e-2) | `1x1EE11xEE11ExEEE` | >5 (3.0e-5) | >5 | – |
| **x+y** | **d=4** | exact | `11xE1EE1y1EE1EE` = eml(ln x, e^{e−y}) = **x + y − e** (K=15) | 2/2/1 | >5 | `add_tree_depth4(_real)` |
| x−y | d=4 | exact | `11xE1EEy1EE` = eml(ln x, e^y) (K=11) | 2/2/1 | – | `sub_tree_real` |
| x·y | no | 1.3e-1 (5.9e-1) | `11xEy1EEE11EyxEEx1xEEEE` | >5 (6.0e-3) | **2** (ln x, ln y) | `mul_loglink`, `monomial_loglink` |
| x/y | no | 1.5e-1 (4.6e-1) | `1yxE1EE1xE1yEyxEEEE` | >5 (2.0e-2) | **2** | `monomial_loglink` |
| x/y² | no | 1.4e-1 (7.3e-1) | `1yxE1xEEE111EExEE` | >5 (1.5e-2) | **2** | `monomial_loglink` |
| x²+y² | no | 5.8e-2 (1.5e-1) | `111EE11EyyEEE1xxEE111EEEE` | >5 (7.1e-3) | >5 (3.6e-2) | – |
| √(x²+y²) | no | 1.0e-1 (2.9e-1) | `111ExxEEE11EyyxEEEE` | >5 (1.7e-2) | >5 | – |
| exp(−x·y) | no | 2.8e-1 (6.9e-1) | `yy1E1yEEE11xEE1yEyxEEEE` | >5 (6.1e-2) | >5 | – |

The numbers in parentheses in the width column are the best depth-≤4, K=5 relative RMS. The full formulas, the fitted a and b at 20 digits, and the per-depth errors are in the jsonl files.

**Paper check.**
- x·y is **not** reachable at depth 4, even up to an affine map. The best error is 13 %, and this is exhaustive over the real-valued trees.
- x + y **is** reachable at depth 4 if an affine offset is allowed: x + y = e + eml(ln x, exp(e − y)), with K = 15. The paper's K = 19 / 27 trees give x + y with no offset. So "x+y needs depth > 4" holds only for the pure tree with a = 0.
- x² is not reachable at depth 4. Its shortest known tree has K = 17 and depth 8.

**Lean** (`lean/EmlProofs/Atlas.lean`, imported in `EmlProofs.lean`):
- **New theorems:** `add_tree_depth4` (complex x ≠ 0, −π < im y < π) and `add_tree_depth4_real`; `eval_add_depth4_diag` (as a `Tree`, with K = 15 and depth = 4 checked by `rfl`); `log_eq_depth1`; `abs_eq_depth2`; `rpow_loglink`; `monomial_loglink`; `mul_loglink`.
- `lake build` succeeds with **0 sorry**. The axioms are only propext, Classical.choice and Quot.sound.
- **No rigorous error bounds were proved for the approximations.** The errors above are numerical: mpmath at 50 digits on a 400-point (1-var) or 900-point (2-var) grid. These are not certified sup-norm bounds between grid points.

## Takeaways
1. **What depth 4 reaches exactly:** the "exp/log-monomial" targets: e^x, ln x, x, 1/x, e^{−x}, x − y and (with a = e) x + y. **Everything else is not exact:** powers other than ±1, x ln x, trig, Gaussian, sigmoids, x·y, x/y and x²+y². This was checked exhaustively over all 2.1M (1-var) and 467M (2-var) real-valued depth-4 trees.
2. **What depth costs and buys:** each extra depth level multiplies the search space by about 40× to 20,000× but cuts the single-tree error only about 2–10×. Smooth 1-var targets end at 0.3–6 % relative RMS at depth 4. Products and quotients of two variables end at 13–28 %.
3. **Width is worth more than depth for approximation:** at depth 4, K = 5 trees reach 1e-4 to 1e-5 on most 1-var targets. But no target that is not exact at depth 4 reaches < 1e-6 with K ≤ 5 (√x comes closest at 1.3e-6). Width compensates for depth numerically, not exactly.
4. **The log link is the real unlock:** y = exp(a + Σ b_k T_k) makes every power law and monomial x^p y^q exact with K = number of variables and **depth 1** (T = eml(1, x_j) = e − ln x_j). This is proved in Lean. With the identity link, x·y and x²+y² stay at 0.6–0.7 % error even with K = 5 at depth 4.
5. **What still fails:** additive mixtures of different primitives (x²+y², √(x²+y²), exp(−x·y), sin, the sigmoids) are exact under neither link at depth ≤ 4 with K ≤ 5. They need depth ≥ 5 subtrees (squares, products) inside a sum, or a two-layer (log-link of sums) structure.
