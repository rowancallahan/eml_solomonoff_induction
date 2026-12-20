import EmlProofs.Basic

/-!
# Arithmetic from EML

Trees found by exhaustive search (ours, with Mathlib's `log 0 = 0` semantics,
which agrees with the paper's direct-search column of Table 4 for these entries).
Abbreviations used in comments: `L(z) = eml(1, eml(eml(1, z), 1))` (the ln tree),
`X(z) = eml(z, 1)` (exp).
-/

open Complex
open scoped Real

noncomputable section

namespace Eml

lemma real_strip (x : ℝ) : -π < (x : ℂ).im ∧ (x : ℂ).im ≤ π := by
  simp [Real.pi_pos, Real.pi_pos.le]

/-- **Subtraction** `x - y = eml(L(x), eml(y, 1))`  (K = 11).
Valid for `x ≠ 0` and `y` in the strip `-π < im y ≤ π` (so: all real `x ≠ 0`, all real `y`). -/
theorem sub_tree (x y : ℂ) (hx : x ≠ 0) (h1 : -π < y.im) (h2 : y.im ≤ π) :
    eml (eml 1 (eml (eml 1 x) 1)) (eml y 1) = x - y := by
  rw [eml_def (eml 1 _), exp_ln_tree x hx, eml_x_one, log_exp h1 h2]

theorem sub_tree_real (x y : ℝ) (hx : x ≠ 0) :
    eml (eml 1 (eml (eml 1 x) 1)) (eml y 1) = ((x - y : ℝ) : ℂ) := by
  rw [sub_tree _ _ (by exact_mod_cast hx) (real_strip y).1 (real_strip y).2]; push_cast; ring

/-- `x - 1 = eml(L(x), eml(1, 1))`  (K = 11), `x ≠ 0`. -/
theorem sub_one_tree (x : ℂ) (hx : x ≠ 0) :
    eml (eml 1 (eml (eml 1 x) 1)) (eml 1 1) = x - 1 := by
  simpa using sub_tree x 1 hx (by simp [Real.pi_pos]) (by simp [Real.pi_pos.le])

/-- **Negation** `-x = eml(L(eml(1, eml(x, 1))), eml(eml(1, 1), 1))`  (K = 17),
i.e. `(e - x) - e`.  Valid in the strip except at `x = e`. -/
theorem neg_tree (x : ℂ) (h1 : -π < x.im) (h2 : x.im ≤ π) (he : x ≠ E) :
    eml (eml 1 (eml (eml 1 (eml 1 (eml x 1))) 1)) (eml (eml 1 1) 1) = -x := by
  have hz : E - x ≠ 0 := sub_ne_zero.mpr (Ne.symm he)
  have hE1 : -π < E.im := by rw [E_im]; linarith [Real.pi_pos]
  have hE2 : E.im ≤ π := by rw [E_im]; linarith [Real.pi_pos]
  rw [eml_one_one, e_sub x h1 h2, sub_tree _ _ hz hE1 hE2]; ring

theorem neg_tree_real (x : ℝ) (he : (x : ℂ) ≠ E) :
    eml (eml 1 (eml (eml 1 (eml 1 (eml x 1))) 1)) (eml (eml 1 1) 1) = ((-x : ℝ) : ℂ) := by
  rw [neg_tree _ (real_strip x).1 (real_strip x).2 he]; push_cast; ring

/-- The excluded point is genuine: at `x = e` the negation tree gives `1 - e`, not `-e`
(because Mathlib's `log 0 = 0`; the paper instead uses `ln 0 = -∞`). -/
theorem neg_tree_at_e :
    eml (eml 1 (eml (eml 1 (eml 1 (eml E 1))) 1)) (eml (eml 1 1) 1) = 1 - E := by
  have hE1 : -π < E.im := by rw [E_im]; linarith [Real.pi_pos]
  have hE2 : E.im ≤ π := by rw [E_im]; linarith [Real.pi_pos]
  rw [e_sub E hE1 hE2, sub_self, ln_tree 0 (by simp; exact Real.pi_pos.ne), log_zero,
    eml_one_one, eml_x_one, eml_def, exp_zero, log_exp hE1 hE2]

/-- **Reciprocal** `1/x = eml(eml(L(eml(1, x)), eml(eml(1, 1), 1)), 1)`  (K = 17),
i.e. `exp((e - log x) - e)`.  Valid for `x ≠ 0`, `x ≠ e^e`. -/
theorem inv_tree (x : ℂ) (hx : x ≠ 0) (hee : x ≠ exp E) :
    eml (eml (eml 1 (eml (eml 1 (eml 1 x)) 1)) (eml (eml 1 1) 1)) 1 = x⁻¹ := by
  have hz : E - log x ≠ 0 := by
    intro h; apply hee; rw [← exp_log hx, ← sub_eq_zero.mp h]
  have hE1 : -π < E.im := by rw [E_im]; linarith [Real.pi_pos]
  have hE2 : E.im ≤ π := by rw [E_im]; linarith [Real.pi_pos]
  have : eml 1 x = E - log x := rfl
  rw [eml_one_one, this, sub_tree _ _ hz hE1 hE2, eml_x_one, sub_sub_cancel_left, exp_neg,
    exp_log hx]

lemma E_sub_log_ne (y : ℂ) (hy : y ≠ 0) (hee : y ≠ exp E) : E - log y ≠ 0 := by
  intro h; apply hee; rw [← exp_log hy, ← sub_eq_zero.mp h]

/-- **Multiplication** `x·y = eml(eml(1, eml(eml(L(eml(1, y)), x), 1)), 1)`  (K = 17).
Valid for `x ≠ 0`, `y ≠ 0`, `y ≠ e^e`; no branch condition. -/
theorem mul_tree (x y : ℂ) (hx : x ≠ 0) (hy : y ≠ 0) (hee : y ≠ exp E) :
    eml (eml 1 (eml (eml (eml 1 (eml (eml 1 (eml 1 y)) 1)) x) 1)) 1 = x * y := by
  have hw : eml (eml 1 (eml (eml 1 (eml 1 y)) 1)) x = E - (log x + log y) := by
    rw [eml_def (eml 1 _), show eml 1 y = E - log y from rfl,
      exp_ln_tree _ (E_sub_log_ne y hy hee)]; ring
  rw [hw, ee_div _ (by rw [eml_x_one]; exact exp_ne_zero _), eml_x_one, exp_sub,
    div_div_cancel₀ (exp_ne_zero _), exp_add, exp_log hx, exp_log hy]

/-- **Square** `x² = eml(eml(1, eml(eml(L(eml(1, x)), x), 1)), 1)`  (K = 17):
the multiplication tree with `y := x`.  Valid for `x ≠ 0`, `x ≠ e^e`. -/
theorem sq_tree (x : ℂ) (hx : x ≠ 0) (hee : x ≠ exp E) :
    eml (eml 1 (eml (eml (eml 1 (eml (eml 1 (eml 1 x)) 1)) x) 1)) 1 = x ^ 2 := by
  rw [mul_tree x x hx hx hee, sq]

/-- **Division** `x/y = eml(eml(L(eml(1, y)), eml(eml(1, x), 1)), 1)`  (K = 17).
Valid for `x ≠ 0`, `y ≠ 0`, `y ≠ e^e`; no branch condition. -/
theorem div_tree (x y : ℂ) (hx : x ≠ 0) (hy : y ≠ 0) (hee : y ≠ exp E) :
    eml (eml (eml 1 (eml (eml 1 (eml 1 y)) 1)) (eml (eml 1 x) 1)) 1 = x / y := by
  have hB : eml (eml 1 x) 1 ≠ 0 := by
    rw [ee_div x hx]; exact div_ne_zero (exp_ne_zero _) hx
  rw [eml_x_one, eml_def (eml 1 _), exp_sub, exp_log hB, ee_div x hx,
    show eml 1 y = E - log y from rfl, exp_ln_tree _ (E_sub_log_ne y hy hee), exp_sub, exp_log hy]
  have := exp_ne_zero E
  field_simp

/-- **Addition** by composition: `x + y = eml(L(x), eml(NEG(y), 1))`  (K = 27), where `NEG`
is the K = 17 negation tree.  (The paper reports K = 19 using `ln 0 = -∞`; a meet-in-the-middle
search with Mathlib's `log 0 = 0` found no `E(A,B)` tree with `A, B` of size ≤ 15.)
Valid for `x ≠ 0`, `-π < im y < π`, `y ≠ e`; in particular all real `x ≠ 0`, real `y ≠ e`. -/
theorem add_tree (x y : ℂ) (hx : x ≠ 0) (h1 : -π < y.im) (h2 : y.im < π) (he : y ≠ E) :
    eml (eml 1 (eml (eml 1 x) 1))
      (eml (eml (eml 1 (eml (eml 1 (eml 1 (eml y 1))) 1)) (eml (eml 1 1) 1)) 1) = x + y := by
  rw [neg_tree y h1 h2.le he, sub_tree x (-y) hx (by simp; linarith) (by simp; linarith)]; ring

theorem add_tree_real (x y : ℝ) (hx : x ≠ 0) (he : (y : ℂ) ≠ E) :
    eml (eml 1 (eml (eml 1 x) 1))
      (eml (eml (eml 1 (eml (eml 1 (eml 1 (eml y 1))) 1)) (eml (eml 1 1) 1)) 1) =
      ((x + y : ℝ) : ℂ) := by
  rw [add_tree _ _ (by exact_mod_cast hx) (by simp [Real.pi_pos]) (by simp [Real.pi_pos]) he]
  push_cast; ring

end Eml
