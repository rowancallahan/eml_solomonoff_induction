import Mathlib

/-!
# The EML operator `eml x y = exp x - log y`

Odrzywołek (arXiv:2603.21852) shows that `eml` together with the constant `1`
generates the scientific-calculator elementary functions.  We work over `ℂ` with
Mathlib's principal-branch `Complex.log` (note: Mathlib sets `log 0 = 0`, a junk
value, which is why some identities below exclude isolated points).

Everything here is about the exact functions `Complex.exp`, `Complex.log`,
`Real.log`, … — no floating point is involved.
-/

open Complex
open scoped Real

noncomputable section

namespace Eml

/-- The EML Sheffer operator. -/
def eml (x y : ℂ) : ℂ := exp x - log y

/-- Euler's number `e = exp 1`, as a complex number. -/
abbrev E : ℂ := exp 1

lemma E_im : E.im = 0 := by simpa using Complex.exp_ofReal_im 1

lemma eml_def (x y : ℂ) : eml x y = exp x - log y := rfl

/-! ## Basic identities -/

/-- `exp x = eml(x, 1)`  (K = 3). -/
theorem eml_x_one (x : ℂ) : eml x 1 = exp x := by simp [eml]

/-- `e = eml(1, 1)`  (K = 3). -/
theorem eml_one_one : eml 1 1 = E := by simp [eml]

/-- `e - x = eml(1, eml(x, 1))`, valid on the strip `-π < im x ≤ π` (all real `x`). -/
theorem e_sub (x : ℂ) (h1 : -π < x.im) (h2 : x.im ≤ π) :
    eml 1 (eml x 1) = E - x := by
  simp only [eml_def, log_one, sub_zero, log_exp h1 h2]

theorem e_sub_real (x : ℝ) : eml 1 (eml x 1) = E - x :=
  e_sub x (by simpa using Real.pi_pos) (by simpa using Real.pi_pos.le)

/-- `e^e / x = eml(eml(1, x), 1)` for every `x ≠ 0`. -/
theorem ee_div (x : ℂ) (hx : x ≠ 0) : eml (eml 1 x) 1 = exp E / x := by
  simp only [eml_def, log_one, sub_zero]; rw [exp_sub, exp_log hx]

/-- `exp(e - x) = eml(eml(1, eml(x, 1)), 1)` on the strip (all real `x`). -/
theorem exp_e_sub (x : ℂ) (h1 : -π < x.im) (h2 : x.im ≤ π) :
    eml (eml 1 (eml x 1)) 1 = exp (E - x) := by
  rw [e_sub x h1 h2, eml_x_one]

/-- The same tree written as `e^e · exp(-x)`. -/
theorem ee_mul_exp_neg (x : ℂ) (h1 : -π < x.im) (h2 : x.im ≤ π) :
    eml (eml 1 (eml x 1)) 1 = exp E * exp (-x) := by
  rw [exp_e_sub x h1 h2, sub_eq_add_neg, exp_add]

/-! ## The logarithm `ln x = eml(1, eml(eml(1, x), 1))`  (K = 7) -/

/-- Imaginary part of the intermediate `e - log x`. -/
lemma im_E_sub_log (x : ℂ) : (E - log x).im = -x.arg := by
  simp [E_im, log_im]

/-- `ln` tree: valid for every complex `x` off the negative real axis
(`arg x ≠ π`; this includes `x = 0`, where both sides are Mathlib's junk `0`). -/
theorem ln_tree (x : ℂ) (hx : x.arg ≠ π) : eml 1 (eml (eml 1 x) 1) = log x := by
  have h1 : -π < (E - log x).im := by
    rw [im_E_sub_log]; linarith [lt_of_le_of_ne (arg_le_pi x) hx]
  have h2 : (E - log x).im ≤ π := by
    rw [im_E_sub_log]; linarith [neg_pi_lt_arg x]
  simp only [eml_def, log_one, sub_zero]; rw [log_exp h1 h2]; ring

/-- Real form: `ln x = eml(1, eml(eml(1, x), 1))` for real `x > 0`. -/
theorem ln_tree_real (x : ℝ) (hx : 0 < x) :
    eml 1 (eml (eml 1 x) 1) = (Real.log x : ℂ) := by
  rw [ln_tree _ (by rw [arg_ofReal_of_nonneg hx.le]; exact Real.pi_pos.ne),
    ofReal_log hx.le]

/-- On the negative real axis the tree is off by exactly `-2πi`
(the branch jump the paper mentions). -/
theorem ln_tree_neg_axis (x : ℂ) (hx : x.arg = π) :
    eml 1 (eml (eml 1 x) 1) = log x - 2 * π * I := by
  have hx0 : x ≠ 0 := by rintro rfl; simp at hx; exact Real.pi_pos.ne hx
  -- `log (exp w) = w + 2πi` for `im w = -π`
  set w := E - log x with hw
  have him : w.im = -π := by rw [hw, im_E_sub_log, hx]
  have h1 : -π < (w + 2 * π * I).im := by simp [him]; linarith [Real.pi_pos]
  have h2 : (w + 2 * π * I).im ≤ π := by simp [him]; linarith [Real.pi_pos]
  have : log (exp w) = w + 2 * π * I := by
    rw [← log_exp h1 h2, exp_add, exp_two_pi_mul_I, mul_one]
  simp only [eml_def, log_one, sub_zero]; rw [← hw, this, hw]; ring

/-- The constant `0 = eml(1, eml(eml(1, 1), 1))` = `ln 1`  (K = 7). -/
theorem zero_tree : eml 1 (eml (eml 1 1) 1) = 0 := by
  rw [ln_tree 1 (by simp; exact Real.pi_pos.ne), log_one]

/-- `ln ∘ exp` as trees: `eml(1, eml(eml(1, eml(z, 1)), 1)) = z` on the open strip
(the K = 9 identity tree when `z = x`). -/
theorem ln_exp_tree (z : ℂ) (h1 : -π < z.im) (h2 : z.im < π) :
    eml 1 (eml (eml 1 (eml z 1)) 1) = z := by
  rw [e_sub z h1 h2.le]
  have h3 : -π < (E - z).im := by simp [E_im]; linarith
  have h4 : (E - z).im ≤ π := by simp [E_im]; linarith
  rw [eml_x_one, eml_def, log_exp h3 h4]; ring

/-! ## Key lemma: `exp ∘ ln-tree` is the identity on `ℂ ∖ {0}` (no branch condition) -/

theorem exp_ln_tree (z : ℂ) (hz : z ≠ 0) : exp (eml 1 (eml (eml 1 z) 1)) = z := by
  simp only [eml_def, log_one, sub_zero]
  rw [exp_sub, exp_log (exp_ne_zero _), exp_sub, exp_log hz]
  have := exp_ne_zero E
  field_simp

end Eml
