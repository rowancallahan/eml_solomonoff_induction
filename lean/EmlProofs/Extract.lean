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
