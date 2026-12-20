import EmlProofs.Tree

/-!
# Depth-≤4 atlas: the exact identities found by `depth4_atlas.py`

Exhaustive enumeration of every depth-≤4 tree (one variable: 2,090,916 trees; two variables,
leaves `{1, x, y}`: 467,078,544 trees) found these identities, up to an affine map `a + b·T`.
Identities already proved elsewhere are cited, not repeated:

* `exp x = eml(x,1)` (depth 1): `Eml.eml_x_one`
* `x = e - eml(1, eml(x,1))` (depth 2): `Eml.e_sub_real`
* `1/x = e^{-e} · eml(eml(1,x),1)` (depth 2): `Eml.ee_div`
* `exp(-x) = e^{-e} · eml(eml(1, eml(x,1)), 1)` (depth 3): `Eml.ee_mul_exp_neg`
* `x - y = eml(ln x, eml(y,1))` (depth 4): `Eml.sub_tree_real`

New here: `ln x` at depth 1, `|x|` at depth 2, **`x + y` at depth 4** (K = 15, against the paper's
K = 19 for `x + y` with no affine offset), and the log-link identities for power laws and monomials.
-/

open Complex
open scoped Real

noncomputable section

namespace Eml

/-- `eml(1, x) = e - ln x` for real `x > 0`: so `ln x = e - eml(1, x)` is an affine image of a
depth-1 tree (the atlas's `ln x` entry, K = 3). -/
theorem eml_one_real (x : ℝ) (hx : 0 < x) :
    eml 1 x = ((Real.exp 1 - Real.log x : ℝ) : ℂ) := by
  rw [eml_def, ofReal_sub, ofReal_exp, ofReal_log hx.le, ofReal_one]

theorem log_eq_depth1 (x : ℝ) (hx : 0 < x) :
    ((Real.log x : ℝ) : ℂ) = E - eml 1 x := by
  rw [eml_one_real x hx, Tree.E_eq]; push_cast; ring

/-- `|x| = e - eml(1, eml(x,1))` on `x ≥ 0` (depth 2; on the atlas domain `[0.2, 2]`, `|x| = x`). -/
theorem abs_eq_depth2 (x : ℝ) (hx : 0 ≤ x) : ((|x| : ℝ) : ℂ) = E - eml 1 (eml x 1) := by
  rw [e_sub_real, abs_of_nonneg hx]; ring

/-! ## `x + y` at depth 4 -/

/-- **`x + y - e = eml(ln x, exp(e - y))`**, tree `11xE1EE1y1EE1EE` (K = 15, depth 4):
`eml(eml(1, eml(eml(1,x),1)), eml(eml(1, eml(y,1)), 1))`.
Valid for every complex `x ≠ 0` (no branch condition: `exp ∘ ln-tree = id`) and `-π < im y < π`. -/
theorem add_tree_depth4 (x y : ℂ) (hx : x ≠ 0) (h1 : -π < y.im) (h2 : y.im < π) :
    eml (eml 1 (eml (eml 1 x) 1)) (eml (eml 1 (eml y 1)) 1) = x + y - E := by
  have hy : -π < (E - y).im ∧ (E - y).im ≤ π := by
    simp only [sub_im, E_im, zero_sub]; constructor <;> linarith
  rw [exp_e_sub y h1 h2.le, eml_def (eml 1 (eml (eml 1 x) 1)), exp_ln_tree x hx,
    log_exp hy.1 hy.2]; ring

/-- Real form: `x + y = e + eml(ln x, exp(e - y))` for real `x ≠ 0` and every real `y`. -/
theorem add_tree_depth4_real (x y : ℝ) (hx : x ≠ 0) :
    eml (eml 1 (eml (eml 1 x) 1)) (eml (eml 1 (eml y 1)) 1) = ((x + y - Real.exp 1 : ℝ) : ℂ) := by
  rw [add_tree_depth4 x y (by exact_mod_cast hx) (by simp [Real.pi_pos]) (by simp [Real.pi_pos]),
    Tree.E_eq]; push_cast; ring

/-- As a `Tree` (one variable, `y := x`): `2x - e` at depth 4. -/
theorem eval_add_depth4_diag (x : ℝ) (hx : x ≠ 0) :
    (Tree.node (Tree.lnT Tree.var) (Tree.expESubT Tree.var)).eval x =
      ((2 * x - Real.exp 1 : ℝ) : ℂ) := by
  simp only [Tree.lnT, Tree.expESubT, Tree.eSubT, Tree.expT, Tree.eval_node, Tree.eval_one,
    Tree.eval_var]
  rw [add_tree_depth4_real x x hx]; push_cast; ring

example : (Tree.node (Tree.lnT Tree.var) (Tree.expESubT Tree.var)).K = 15 := rfl
example : (Tree.node (Tree.lnT Tree.var) (Tree.expESubT Tree.var)).depth = 4 := rfl

/-! ## Log link: `y = exp(a + Σ b_k T_k)` makes every power law / monomial exact at depth 1 -/

/-- `x^p = exp(p·e - p·eml(1, x))` for real `x > 0`, real `p` (one depth-1 tree, K = 1 width). -/
theorem rpow_loglink (x p : ℝ) (hx : 0 < x) :
    exp (p * E - p * eml 1 x) = ((x ^ p : ℝ) : ℂ) := by
  rw [eml_one_real x hx, Tree.E_eq, Real.rpow_def_of_pos hx]
  push_cast [ofReal_exp]; congr 1; ring

/-- `x^p · y^q = exp((p+q)·e - p·eml(1,x) - q·eml(1,y))` for real `x, y > 0`
(width 2, depth 1: covers `x·y`, `x/y`, `x/y²` of the atlas). -/
theorem monomial_loglink (x y p q : ℝ) (hx : 0 < x) (hy : 0 < y) :
    exp ((p + q) * E - p * eml 1 x - q * eml 1 y) = ((x ^ p * y ^ q : ℝ) : ℂ) := by
  rw [eml_one_real x hx, eml_one_real y hy, Tree.E_eq, Real.rpow_def_of_pos hx,
    Real.rpow_def_of_pos hy, ← Real.exp_add]
  push_cast [ofReal_exp]; congr 1; ring

theorem mul_loglink (x y : ℝ) (hx : 0 < x) (hy : 0 < y) :
    exp (2 * E - eml 1 x - eml 1 y) = ((x * y : ℝ) : ℂ) := by
  have := monomial_loglink x y 1 1 hx hy
  simp only [Real.rpow_one] at this; rw [← this]; congr 1; push_cast; ring

end Eml
