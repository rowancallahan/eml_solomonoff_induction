import EmlProofs.Graph

/-!
# Tactics for certified extraction (`extract_lean.py`)

A recovered graph is written as a `Graph.Model` term; its certificate states `evalId G x = f x`
(or `evalLog`) for the extracted closed form `f`, on the stated domain. The proof:
1. `Model.pred_eq` moves to the real shadow (needs `Model.Ok`: real weights, positive `log` arguments);
2. `simp` evaluates the shadow; `ring_nf` normalises the exponent;
3. `exp`/`log` lemmas with `positivity` side conditions, then `field_simp` / `ring`.
-/

open Complex

namespace Eml.Graph

@[simp] lemma exp_one_re : (Complex.exp 1).re = Real.exp 1 := by
  rw [← ofReal_one, exp_ofReal_re]

lemma exp_mul_log (c x : ℝ) (hx : 0 < x) : Real.exp (Real.log x * c) = x ^ c := by
  rw [Real.rpow_def_of_pos hx]

lemma exp_mul_log' (c x : ℝ) (hx : 0 < x) : Real.exp (c * Real.log x) = x ^ c := by
  rw [Real.rpow_def_of_pos hx, mul_comm]

/-- extended per generated file (one rule per side condition `c_i`): close `0 < A` from `c_i : 0 < B` when `A = B` by ring -/
syntax "eml_pos_hyp" : tactic
macro "eml_pos" : tactic => `(tactic| first | positivity | linarith | eml_pos_hyp)

lemma eml_one_re (x : ℝ) (h : 0 < x) : (eml 1 (x : ℂ)).re = Real.exp 1 - Real.log x := by
  have := Slot.eml_ofReal 1 x h; simp only [Complex.ofReal_one] at this; rw [this]; exact Complex.ofReal_re _

lemma eml_one_im (x : ℝ) (h : 0 < x) : (eml 1 (x : ℂ)).im = 0 := by
  have := Slot.eml_ofReal 1 x h; simp only [Complex.ofReal_one] at this; rw [this]; exact Complex.ofReal_im _

lemma sin_slot1 (x : ℝ) : I * cexp (I * ↑x) * (-1/2) + I * cexp (-(I * ↑x)) * 2⁻¹ = ((Real.sin x : ℝ) : ℂ) := by
  rw [Complex.ofReal_sin, Complex.sin]; ring_nf

lemma sin_slot2 (x : ℝ) : -1/2 * I * cexp (I * ↑x) + 2⁻¹ * I * cexp (-(I * ↑x)) = ((Real.sin x : ℝ) : ℂ) := by
  rw [Complex.ofReal_sin, Complex.sin]; ring_nf

lemma eml_one_ofReal (x : ℝ) (h : 0 < x) : eml 1 (x : ℂ) = ((Real.exp 1 - Real.log x : ℝ) : ℂ) := by
  have := Slot.eml_ofReal 1 x h; simpa using this

lemma eml_one_cexp (r : ℝ) : eml 1 (cexp (r : ℂ)) = ((Real.exp 1 - r : ℝ) : ℂ) := by
  have := Slot.eml_ofReal 1 (Real.exp r) (Real.exp_pos r); rw [Real.log_exp] at this; simpa [Complex.ofReal_exp] using this

lemma eml_one_cexp_neg (r : ℝ) : eml 1 (cexp (-(r : ℂ))) = ((Real.exp 1 + r : ℝ) : ℂ) := by
  have := eml_one_cexp (-r); simpa [sub_neg_eq_add] using this

lemma sin_cast (x : ℝ) : Complex.sin (x : ℂ) = ((Real.sin x : ℝ) : ℂ) := (Complex.ofReal_sin x).symm

lemma cexp_one_cast : cexp 1 = ((Real.exp 1 : ℝ) : ℂ) := by rw [Complex.ofReal_exp]; simp

lemma log_lt_of_sq_div (a b : ℝ) (ha : 0 < a) (hb : 0 < b) (h : 0 < 1 + -1 * a ^ 2 * (b ^ 2)⁻¹) : Real.log a < Real.log b := by
  have hb2 : 0 < b ^ 2 := by positivity
  have h2 : a ^ 2 * (b ^ 2)⁻¹ < 1 := by linarith
  have h3 : a ^ 2 < b ^ 2 := by
    have := mul_lt_mul_of_pos_right h2 hb2
    rwa [one_mul, mul_assoc, inv_mul_cancel₀ hb2.ne', mul_one] at this
  have h4 : a < b := by
    by_contra hh; push Not at hh; nlinarith
  exact Real.log_lt_log ha h4

/-- Prove `Model.Ok` for a concrete graph `G` (pass its definition). -/
syntax "eml_ok" "[" Lean.Parser.Tactic.simpLemma,* "]" : tactic
macro_rules
  | `(tactic| eml_ok [$ds,*]) => `(tactic| (
      simp [Model.Ok, Slot.Ok, Slot.evalR, Slot.const, Slot.var, E_im, -Complex.ofReal_exp, $ds,*] <;>
      repeat' (apply And.intro)) <;> eml_pos)

/-- Close the real identity after the shadow has been evaluated. -/
macro "eml_close" : tactic => `(tactic| (
  ring_nf <;>
  (try simp (disch := eml_pos) only [Real.exp_add, Real.exp_sub, Real.exp_neg, Real.exp_log, Real.log_exp,
      exp_mul_log, exp_mul_log', Real.rpow_ofNat, Real.rpow_neg_one, Real.rpow_one, Real.rpow_neg,
      Real.sqrt_eq_rpow]) <;>
  (try field_simp) <;> (try ring_nf)))

end Eml.Graph
