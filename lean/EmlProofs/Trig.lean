import EmlProofs.Tree

/-!
# Tree combinators, the constants `-1, 2, i`, and `cos`, `sin` as EML trees

The arithmetic theorems of `Arith.lean` are packaged as tree combinators with
denotation lemmas (each carrying its exact side conditions).  Composing them gives
explicit (large) EML trees for `i`, `cos x`, `sin x` — the complex intermediates the
paper refers to.  These trees are *not* minimal (the paper's search bounds are
K > 55 for `i`); they are certified.
-/

open Complex
open scoped Real

noncomputable section

namespace Eml
namespace Tree

/-! ## Combinators -/

/-- `S - T = eml(ln S, eml(T, 1))` -/
def subT (S T : Tree) : Tree := node (lnT S) (expT T)
/-- `-T = (e - T) - e` -/
def negT (T : Tree) : Tree := subT (eSubT T) eT
/-- `1/T = exp((e - ln T) - e)` -/
def invT (T : Tree) : Tree := node (subT (node one T) eT) one
/-- `S / T` -/
def divT (S T : Tree) : Tree := node (node (lnT (node one T)) (eeDivT S)) one
/-- `S + T = S - (-T)` -/
def addT (S T : Tree) : Tree := subT S (negT T)

section
variable (S T : Tree) (x : ℂ)

lemma strip_of_abs_le_one (z : ℂ) (h : |z.im| ≤ 1) : -π < z.im ∧ z.im < π := by
  have := Real.pi_gt_three; constructor <;> linarith [abs_le.mp h]

theorem eval_subT (hS : S.eval x ≠ 0) (h1 : -π < (T.eval x).im) (h2 : (T.eval x).im ≤ π) :
    (subT S T).eval x = S.eval x - T.eval x := by
  show eml (eml 1 (eml (eml 1 (S.eval x)) 1)) (eml (T.eval x) 1) = _
  exact sub_tree _ _ hS h1 h2

theorem eval_negT (h1 : -π < (T.eval x).im) (h2 : (T.eval x).im ≤ π) (he : T.eval x ≠ E) :
    (negT T).eval x = -T.eval x := by
  show eml (eml 1 (eml (eml 1 (eml 1 (eml (T.eval x) 1))) 1)) (eml (eml 1 1) 1) = _
  exact neg_tree _ h1 h2 he

theorem eval_invT (h0 : T.eval x ≠ 0) (he : T.eval x ≠ exp E) :
    (invT T).eval x = (T.eval x)⁻¹ := by
  show eml (eml (eml 1 (eml (eml 1 (eml 1 (T.eval x))) 1)) (eml (eml 1 1) 1)) 1 = _
  exact inv_tree _ h0 he

theorem eval_mulT (hS : S.eval x ≠ 0) (hT : T.eval x ≠ 0) (he : T.eval x ≠ exp E) :
    (mulT S T).eval x = S.eval x * T.eval x := by
  show eml (eml 1 (eml (eml (eml 1 (eml (eml 1 (eml 1 (T.eval x))) 1)) (S.eval x)) 1)) 1 = _
  exact mul_tree _ _ hS hT he

theorem eval_divT (hS : S.eval x ≠ 0) (hT : T.eval x ≠ 0) (he : T.eval x ≠ exp E) :
    (divT S T).eval x = S.eval x / T.eval x := by
  show eml (eml (eml 1 (eml (eml 1 (eml 1 (T.eval x))) 1)) (eml (eml 1 (S.eval x)) 1)) 1 = _
  exact div_tree _ _ hS hT he

theorem eval_addT (hS : S.eval x ≠ 0) (h1 : -π < (T.eval x).im) (h2 : (T.eval x).im < π)
    (he : T.eval x ≠ E) : (addT S T).eval x = S.eval x + T.eval x := by
  show eml (eml 1 (eml (eml 1 (S.eval x)) 1))
    (eml (eml (eml 1 (eml (eml 1 (eml 1 (eml (T.eval x) 1))) 1)) (eml (eml 1 1) 1)) 1) = _
  exact add_tree _ _ hS h1 h2 he

end

/-! ## Facts about `e` and `e^e` used as side conditions -/

lemma one_lt_exp_one : (1 : ℝ) < Real.exp 1 := by
  have := Real.exp_one_gt_d9; linarith

lemma two_lt_exp_one : (2 : ℝ) < Real.exp 1 := by
  have := Real.exp_one_gt_d9; linarith

lemma expE_eq : exp E = ((Real.exp (Real.exp 1) : ℝ) : ℂ) := by
  show exp (exp 1) = _
  rw [← ofReal_one, ← ofReal_exp, ← ofReal_exp]

lemma two_lt_expE : (2 : ℝ) < Real.exp (Real.exp 1) :=
  two_lt_exp_one.trans (Real.exp_lt_exp.mpr one_lt_exp_one)

lemma E_ne_one : E ≠ 1 := by
  intro h; have := congrArg Complex.re h; simp [Complex.exp_re] at this

lemma ne_E_of_im (z : ℂ) (h : z.im ≠ 0) : z ≠ E := by
  rintro rfl; exact h E_im

lemma ne_expE_of_im (z : ℂ) (h : z.im ≠ 0) : z ≠ exp E := by
  rintro rfl; apply h; rw [expE_eq, ofReal_im]

lemma ne_E_of_norm_one (z : ℂ) (h : ‖z‖ = 1) : z ≠ E := by
  rintro rfl; rw [E_eq, norm_real, Real.norm_eq_abs, abs_of_pos (Real.exp_pos 1)] at h
  linarith [one_lt_exp_one]

lemma ne_expE_of_norm_one (z : ℂ) (h : ‖z‖ = 1) : z ≠ exp E := by
  rintro rfl; rw [expE_eq, norm_real, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)] at h
  linarith [two_lt_expE]

/-! ## Constants -/

/-- `e - 1 = eml(1, e)` -/
def eMinusOneT : Tree := node one eT
/-- `-1 = (e - 1) - e`  (K = 17, matches the paper's direct-search count without `-∞`). -/
def minusOneT : Tree := subT eMinusOneT eT
/-- `2 = 1 - (-1)` -/
def twoT : Tree := subT one minusOneT
/-- `-iπ = ln(-1)` evaluated by the EML ln-tree (lands on the other side of the cut). -/
def negPiIT : Tree := lnT minusOneT
/-- `-iπ/2` -/
def halfNegPiIT : Tree := divT negPiIT twoT
/-- `-i = exp(-iπ/2)` -/
def negIT : Tree := expT halfNegPiIT
/-- the imaginary unit `i = -(-i)` -/
def iT : Tree := negT negIT

lemma E_strip : -π < E.im ∧ E.im ≤ π := by
  rw [E_im]; exact ⟨by linarith [Real.pi_pos], Real.pi_pos.le⟩

theorem eval_eMinusOne (x : ℂ) : eMinusOneT.eval x = E - 1 := by
  show eml 1 (eml 1 1) = _
  rw [eml_one_one, eml_def, log_exp (by simp [Real.pi_pos]) (by simp [Real.pi_pos.le])]

theorem eval_minusOne (x : ℂ) : minusOneT.eval x = -1 := by
  have h : eMinusOneT.eval x ≠ 0 := by
    rw [eval_eMinusOne]; exact sub_ne_zero.mpr E_ne_one
  rw [minusOneT, eval_subT _ _ _ h (by simp [eT, eml_one_one, E_strip.1])
    (by simp [eT, eml_one_one, E_strip.2]), eval_eMinusOne]
  simp [eT, eml_one_one]

theorem eval_two (x : ℂ) : twoT.eval x = 2 := by
  rw [twoT, eval_subT _ _ _ (by simp) (by rw [eval_minusOne]; simp [Real.pi_pos])
    (by rw [eval_minusOne]; simp [Real.pi_pos.le]), eval_minusOne]; norm_num

theorem eval_negPiI (x : ℂ) : negPiIT.eval x = -(π * I) := by
  show eml 1 (eml (eml 1 (minusOneT.eval x)) 1) = _
  rw [eval_minusOne, ln_tree_neg_axis _ arg_neg_one, log_neg_one]; ring

theorem two_ne_expE : (2 : ℂ) ≠ exp E := by
  rw [expE_eq]; intro h
  have := congrArg Complex.re h
  simp only [re_ofNat, ofReal_re] at this; linarith [two_lt_expE]

theorem eval_halfNegPiI (x : ℂ) : halfNegPiIT.eval x = -(π / 2 * I) := by
  rw [halfNegPiIT, eval_divT _ _ _
    (by rw [eval_negPiI]; simp [Real.pi_pos.ne', I_ne_zero])
    (by rw [eval_two]; norm_num) (by rw [eval_two]; exact two_ne_expE),
    eval_negPiI, eval_two]; ring

theorem eval_negI (x : ℂ) : negIT.eval x = -I := by
  show eml (halfNegPiIT.eval x) 1 = _
  rw [eml_x_one, eval_halfNegPiI, ← neg_mul, ← ofReal_ofNat, ← ofReal_div, ← ofReal_neg,
    exp_mul_I, ← ofReal_cos, ← ofReal_sin]
  simp [Real.cos_neg, Real.sin_neg]

theorem eval_i (x : ℂ) : iT.eval x = I := by
  rw [iT, eval_negT _ _ (by rw [eval_negI]; simp; linarith [Real.pi_gt_three])
    (by rw [eval_negI]; simp; linarith [Real.pi_gt_three])
    (by rw [eval_negI]; exact ne_E_of_im _ (by simp)), eval_negI, neg_neg]

/-! ## cos and sin -/

/-- `e^{ix} = exp(x · i)` -/
def expIT : Tree := expT (mulT var iT)
/-- `cos x = (e^{ix} + 1/e^{ix}) / 2` -/
def cosT : Tree := divT (addT expIT (invT expIT)) twoT
/-- `sin x = (e^{ix} - 1/e^{ix}) / (2i)` -/
def sinT : Tree := divT (subT expIT (invT expIT)) (mulT twoT iT)

theorem eval_expI (x : ℝ) (hx : x ≠ 0) : expIT.eval x = exp (x * I) := by
  show eml ((mulT var iT).eval x) 1 = _
  rw [eml_x_one, eval_mulT _ _ _ (by simpa using hx) (by rw [eval_i]; exact I_ne_zero)
    (by rw [eval_i]; exact ne_expE_of_im _ (by simp)), eval_i, eval_var]

lemma norm_expI (x : ℝ) : ‖exp (x * I)‖ = 1 := norm_exp_ofReal_mul_I x

lemma expI_inv (x : ℝ) : (exp (x * I))⁻¹ = exp ((-x : ℝ) * I) := by
  rw [← exp_neg]; push_cast; ring_nf

theorem eval_invExpI (x : ℝ) (hx : x ≠ 0) : (invT expIT).eval x = exp ((-x : ℝ) * I) := by
  rw [eval_invT _ _ (by rw [eval_expI x hx]; exact exp_ne_zero _)
    (by rw [eval_expI x hx]; exact ne_expE_of_norm_one _ (norm_expI x)), eval_expI x hx, expI_inv]

/-- **cos as an EML tree**, for real `x ≠ 0` with `cos x ≠ 0`. -/
theorem eval_cos (x : ℝ) (hx : x ≠ 0) (hc : Real.cos x ≠ 0) :
    cosT.eval x = (Real.cos x : ℂ) := by
  have hsum : (addT expIT (invT expIT)).eval x = 2 * (Real.cos x : ℂ) := by
    rw [eval_addT _ _ _ (by rw [eval_expI x hx]; exact exp_ne_zero _)
      (strip_of_abs_le_one _ (by rw [eval_invExpI x hx, exp_ofReal_mul_I_im]; exact Real.abs_sin_le_one _)).1
      (strip_of_abs_le_one _ (by rw [eval_invExpI x hx, exp_ofReal_mul_I_im]; exact Real.abs_sin_le_one _)).2
      (by rw [eval_invExpI x hx]; exact ne_E_of_norm_one _ (norm_expI _)),
      eval_expI x hx, eval_invExpI x hx, exp_mul_I, exp_mul_I]
    push_cast; simp only [Complex.cos_neg, Complex.sin_neg]; ring
  rw [cosT, eval_divT _ _ _ (by rw [hsum]; exact mul_ne_zero two_ne_zero (ofReal_ne_zero.mpr hc)) (by rw [eval_two]; norm_num)
    (by rw [eval_two]; exact two_ne_expE), hsum, eval_two]; ring

/-- **sin as an EML tree**, for real `x ≠ 0` with `sin x ≠ 0`. -/
theorem eval_sin (x : ℝ) (hx : x ≠ 0) (hs : Real.sin x ≠ 0) :
    sinT.eval x = (Real.sin x : ℂ) := by
  have hdiff : (subT expIT (invT expIT)).eval x = 2 * I * (Real.sin x : ℂ) := by
    rw [eval_subT _ _ _ (by rw [eval_expI x hx]; exact exp_ne_zero _)
      (strip_of_abs_le_one _ (by rw [eval_invExpI x hx, exp_ofReal_mul_I_im]; exact Real.abs_sin_le_one _)).1
      (strip_of_abs_le_one _ (by rw [eval_invExpI x hx, exp_ofReal_mul_I_im]; exact Real.abs_sin_le_one _)).2.le,
      eval_expI x hx, eval_invExpI x hx, exp_mul_I, exp_mul_I]
    push_cast; simp only [Complex.cos_neg, Complex.sin_neg]; ring
  have h2i : (mulT twoT iT).eval x = 2 * I := by
    rw [eval_mulT _ _ _ (by rw [eval_two]; norm_num) (by rw [eval_i]; exact I_ne_zero)
      (by rw [eval_i]; exact ne_expE_of_im _ (by simp)), eval_two, eval_i]
  rw [sinT, eval_divT _ _ _ (by rw [hdiff]; exact mul_ne_zero (mul_ne_zero two_ne_zero I_ne_zero) (ofReal_ne_zero.mpr hs))
    (by rw [h2i]; simp [I_ne_zero]) (by rw [h2i]; exact ne_expE_of_im _ (by simp)), hdiff, h2i]
  field_simp

end Tree
end Eml
