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

/-- Prove `Model.Ok` for a concrete graph `G` (pass its definition). -/
syntax "eml_ok" "[" Lean.Parser.Tactic.simpLemma,* "]" : tactic
macro_rules
  | `(tactic| eml_ok [$ds,*]) => `(tactic| (
      simp [Model.Ok, Slot.Ok, Slot.evalR, Slot.const, Slot.var, E_im, $ds,*] <;>
      repeat' (apply And.intro)) <;> positivity)

/-- Close the real identity after the shadow has been evaluated. -/
macro "eml_close" : tactic => `(tactic| (
  ring_nf <;>
  (try simp (disch := positivity) only [Real.exp_add, Real.exp_sub, Real.exp_neg, Real.exp_log, Real.log_exp,
      exp_mul_log, exp_mul_log', Real.rpow_ofNat, Real.rpow_neg_one, Real.rpow_one, Real.rpow_neg,
      Real.sqrt_eq_rpow]) <;>
  (try field_simp) <;> (try ring_nf)))

end Eml.Graph
