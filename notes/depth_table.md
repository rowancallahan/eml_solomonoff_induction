# How deep must an EML tree be? Target table

Lean: `lean/EmlProofs/Depth.lean` (imported in `EmlProofs.lean`). `lake build` passes with 0 `sorry`.
`#print axioms` on every new top theorem lists only `propext`, `Classical.choice` and `Quot.sound`.
Depths come from `#eval depthTable`, and the main ones are pinned with `decide`.
Lower bounds come from `notes/depth4_atlas.md` and the new scan `depth_lb.py` (`results/depth_lb.jsonl`).

**Conventions**
- depth(leaf) = 0 and depth(eml(A,B)) = 1 + max.
- **affine**: the model output is a + b·T, with real a and b. **pure**: T itself equals the target.
- The leaves are {1, x, y} except in column 4.
- Every theorem is over real inputs, with exact `Real`/`Complex` exp and log and Mathlib's `log 0 = 0`.
- The domains are x > 0 (or 0 < |x| < 1), with isolated points removed. The exact hypotheses are in each theorem; typical ones are x ≠ e, x ≠ e^e and x ≠ 1.

**Caveat on lower bounds.** "≥5" means that an exhaustive scan of every depth-≤4 tree found no exact a + b·T on the grid. Exact means relative RMS < 1e-25 when rescored at 50 digits.
- The domains are x ∈ [0.2, 2], (x,y) ∈ [0.5, 3]², and [0.05, 0.95] for 1/√(1−x²).
- These are numerical results, not Lean proofs.
- Only real-valued trees were scanned. The complex-valued ones were also brute-forced for the atlas's 1-variable targets, but not for the 2-variable targets or the new ones (−x, Hill, 1/√(1−x²), x^y).
- A pure lower bound is at least the affine one.

| target | 1. lower bound on depth (affine) | 2. upper bound: tree, depth, Lean theorem | 3. log link / width: depth per term | 4. free real constants as leaves |
|---|---|---|---|---|
| x | 0 (the leaf x). The smallest eml-node tree that is exact has depth 2 | leaf; affine 2 `e − x` (`e_sub_real`); pure 4 with an eml root (`eval_id9`) | – | same |
| −x | 0 (affine of the leaf) | affine 0; pure 6 `negT` (`neg_tree_real`) | – | same |
| 1/x | **= 2** | affine 2 `e^e/x` (`ee_div`); pure 6 `invT` (`inv_tree`) | log link 1 (`rpow_loglink`) | same |
| x² | ≥5 | 8 `sqT` (`sq_tree`, `eval_sqT`) | log link 1 (`rpow_loglink`) | same (8) |
| x³ | ≥5 | 12 `mulT (sqT x) x` (`eval_cube`) | log link 1 | same |
| √x | ≥5 | 15 `exp(ln x / 2)` (`eval_sqrt`) | log link 1 | 8 for any x^n with n > 0 (construction, unproved) |
| x·y | ≥5 (13 % error at depth 4) | 8 `mulT` (`mul_tree`) | log link 1 per variable, width 2 (`mul_loglink`) | same |
| x/y | ≥5 | 6 `divT` (`div_tree`) | log link 1 per variable, width 2 (`monomial_loglink`) | same |
| x+y | **= 4** for a single tree | affine 4 `x+y−e` (`add_tree_depth4_real`); pure 8 (`add_tree_real`) | width 2, leaves x and y (depth 0) | same |
| x−y | **= 4** for a single tree | 4 (`sub_tree_real`) | width 2, leaves (depth 0) | same |
| x^y | ≥5 (best depth-4 error 11 %) | 9 `exp(ln x · y)` (`eval_rpow`) | log link: log f = y·ln x is still a product, so 8 | same |
| eˣ | **= 1** | 1 (`eml_x_one`) | – | same |
| e⁻ˣ | **= 3** | affine 3 (`ee_mul_exp_neg`); pure 7 | log link 0 (T = leaf x) | same |
| ln x | **= 1** (affine) | affine 1 (`log_eq_depth1`); pure 3 (`ln_tree_real`) | – | same |
| e^{−x²} | ≥5 | affine 11 `expESubT sqT` (`eval_gauss`); pure 15 (`eval_gaussPure`) | log link: the x² row, 8 | same (11) |
| sin x | ≥5 | 42 `sinT` (`eval_sin`) | width 2 with complex b: e^{ix} (30) and e^{−ix} (36), so 36 (parts in `eval_expI`, `eval_invExpI`) | not computed |
| cos x | ≥5 | 48 `cosT` (`eval_cos`) | same, 36 | not computed |
| tanh x | ≥5 | affine 11 `e^e/(1+e^{2x})` (`eval_tanh`) | no gain | 7 (construction, unproved) |
| logistic | ≥5 | affine 10 `e^e/(1+eˣ)` (`eval_logistic`) | no gain | **4** (`logistic_free`, leaf −1) |
| Michaelis–Menten x/(K+x) | ≥5 (K = 1 and K = 2 scanned) | affine 10 with K = 1; depth max(10, d_K + 6) when K is a constant tree of depth d_K (`eval_mm`) | log link: ln x − ln(K+x), width 2, max 11: no gain | **6** for any K (`mm_free`); K + x alone at depth 4 (`addConst_free`) |
| Hill xⁿ/(Kⁿ+xⁿ) | ≥5 (n = 2, K = 1) | affine 14 with n = 2, K = 1 (`eval_hill`); general n and K through `powT` + `mmT`, unproved | no gain | 10 for real n > 0 and K > 0 (construction, unproved) |
| x²+y² | ≥5 | affine 12 `add4T` (`eval_sumSq4`); pure 16 (`eval_sumSq`) | identity link, width 2, depth 8 each | same |
| √(x²+y²) | ≥5 | 24 (`eval_norm`) | log link ½·ln(x²+y²): 19 (construction) | same |
| 1/√(1−x²) | ≥5 | affine 20 (`eval_arcsinD`) | log link 13: one tree ln(1−x²) (`eval_log1mSq`) | about the same |
| c·x^a·y^b | ≥5 (for x·y, x/y, x/y²) | affine; a and b are constant trees A and B: `monoT` (`eval_mono`), depth max(d_B + 17, d_A + 13); 25 for a = b = 2, 8 for x·y | **log link 1 per variable, width = #vars** (`monomial_loglink`) | about 10 (construction, unproved) |

Constants used inside trees: −1 has depth 6, 2 has depth 8 and i has depth 21 (`Trig.lean`). They are why √, tanh, Hill and cos are deep.

**Free constants (column 4).** With real parameter leaves c:
- eml(S, eml(c,1)) = e^S − c (`expSubConst_free`), so shifting by a constant costs 1 level instead of 7–8 (a −1 or 2 tree).
- This matters only when the constant sits **inside** a nonlinearity: K in MM and Hill, the 1 in the logistic, and the exponent n.
- An affine shift at the output is already free under a + b·T.
- Real leaves do not supply i, so sin and cos still need a complex detour.
- The parametric atom of 2606.23179 (a·e^{bx+c} + d·ln(ey+f)) makes affine maps free at *every* node. Under that atom MM, logistic and tanh should drop to about depth 2–3. We did not compute this.

## Summary
1. **Shallow (≤ 4):** x and −x (a leaf), eˣ (1), ln x (1), 1/x (2), e⁻ˣ (3), x−y and x+y as one tree (4, with an affine offset). All of these depths are tight. Linear regression on many variables is width = #vars at depth 0.
2. **Medium (6–12, with the atlas giving ≥5):** x/y (6), x² and x·y (8), x^y (9), logistic and MM (10), e^{−x²}, tanh and x³ (11–12), x²+y² (12 affine).
3. **Deep (≥ 14):** √x (15), Hill (14), 1/√(1−x²) (20), √(x²+y²) (24), sin (42), cos (48). The cost comes from the constants 2 (depth 8) and i (depth 21) built from 1. The gap between ≥5 and these upper bounds is open: none of the trees was minimized at depth 5–8.
4. **Cheapeners:**
   - **The log link** makes every monomial and power law depth 1 per variable (√x: 15 → 1; x·y: 8 → 1).
   - **Width** turns sums into separate shallow terms (x+y: depth 0 per term; x²+y²: 8 per term; cos: 48 → 36 with complex weights).
   - **Free constants** cut constants inside nonlinearities (logistic 10 → 4, MM 10 → 6, x^n 15 → 8).
5. **No cheapener helps much** with e^{−x²}, x^y, sin, cos or √(x²+y²): each needs a genuine product, square or complex intermediate.

## Depth with complex weights, and with the leaves {1, x, i, c}

Lean: `lean/EmlProofs/ComplexWeights.lean` (imported in `EmlProofs.lean`). `lake build` passes with 0 `sorry`, and
`#print axioms` on each new theorem lists only `propext`, `Classical.choice` and `Quot.sound`.

Two grammars are compared with the 1-only reference (column 2 = the table above):
- **Leaves {1, x, i, c}:** no weights, and c is a real parameter leaf. The tree type `TC` gives depths by `rfl`.
  Lower bounds come from `depth_leafi.py` (`results/depth_leafi.jsonl`), an exhaustive depth ≤ 3 scan over the leaves {1, x, i}
  (and {1, x, y, i}) with output Re(a + b·T), b complex, or the log link.
  **No target is exact at depth ≤ 3, so every target needs ≥ 4.** The best depth-3 relative residuals are 6e-5 to 4e-2.
  The free constant c was not scanned.
- **Complex weighted inputs** (`complex_eml.py`): each node input is Σ c_j·(child or x_j) + c_0 with c ∈ ℂ,
  and the output is Re(Σ b_k T_k), b_k ∈ ℂ, optionally under exp (log link). Depth 1 is tight, since a depth-0 term is affine in the variables.

"construction" means the tree is written out from proved parts (`mul_tree`, `sub_tree`, `addConst_free`), but the composite is not a Lean theorem.

| target | 1-only (table above) | leaves {1, x, i, c} | complex weights | Lean (complex weights / leaves) |
|---|---|---|---|---|
| cos ωx, sin ωx | 48, 42 (ω = 1) | **9** for any ω > 0 and x > 0: e^{iωx} = eml(mul(ωx, i), 1), with ωx = e^{e^c−e}·x at depth 4; scan ≥ 4 | **1**: eml(iωx, 1), Re or Re(−i·T) | `cos_depth1`, `sin_depth1` / `TC.cos_leafI`, `TC.sin_leafI`, `TC.depth_expIω` |
| A·cos(ωt + φ) | not computed | 9 (same tree, phase from the complex output b) | **1** | `damped_phase` (γ = 0) |
| e^{−γt}·cos(ωt + φ) | not computed | 10 (construction: the y-slot of mul is eml(c₁, eml(c₂, i)), a complex constant with free real part and Im ∈ (0, π/2), and the scale of the x-slot sets ω/γ) | **1** | `damped_re`, `damped_phase` |
| √(x² + y²) | 24 (log link 19) | 11 under the log link (construction: x − iy = sub(x, mul(y, i)) at depth 10, then eml(1, ·)) | **1** under the log link, coefficient −1 | `norm_re`, `norm_loglink` |
| x² + y² | affine 12 | 11 under the log link (same tree) | **1** under the log link, coefficient −2 | `sumSq_loglink` |
| atan2(y, x), x > 0 | not computed | 11 (same tree, Im part) | **1** | `atan2_im` |
| e^{−x²/2} | affine 11, log link 8 | 8 under the log link (`sq_tree`); i does not help | **2** under the log link, valid for every x ≠ 0 (the branch cancels in exp(2 log x)) | `pow_depth2`, `gauss_depth2` |
| 1/√(1 − v²) | affine 20, log link 13 | 5 under the log link, width 2: eml(1, eml(c, eml(v, 1))) with c = 0 (depth 3) and eml(1, v + K) (depth 5, `addConst_free`) | **1** under the log link, width 2, coefficients −½ | `lorentz_loglink` |
| Michaelis–Menten x/(K + x) | affine 10, free constant 6 | 6 (`mm_free`) | **1** under the log link, width 2: ln x − ln(x + K) (construction) | – / `mm_free` |
| Hill xⁿ/(Kⁿ + xⁿ) | 14 | 10 (unproved) | **3** under the log link, width 2: n ln x − ln(xⁿ + Kⁿ) (construction) | – |
| sin θ₁/sin θ₂, v² sin 2θ/g | not computed | not computed | **2** under the log link: ln(e^{iθ} − e^{−iθ}) = ln 2 + iπ/2 + ln sin θ (construction) | – |

**What this says.**
1. A **leaf** i, without weights, removes the 21-level cost of building i from 1, so sin and cos drop from 42/48 to 9. The remaining 8 levels are the multiplication ωx·i.
2. **Complex weights** remove the multiplication as well, which brings sin, cos, damped oscillations, |z| and atan2 to depth 1, and the Gaussian to depth 2.
3. The price is moved into the prior: each weight is a constant that has to be described (see `notes/complex.md`), not a free part of the 1-only grammar.
