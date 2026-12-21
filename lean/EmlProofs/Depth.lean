import EmlProofs.Atlas
import EmlProofs.Trig

/-!
# Depth upper bounds for the target table (`notes/depth_table.md`)

`T2` is the grammar `S → 1 | x | y | eml(S, S)` (two variables). Each target gets an explicit
tree, its depth by `#eval`/`rfl`, and a theorem giving its exact value on real inputs.
"Affine" means the target is `a + b·T` with real `a, b` (the regression model's output map);
"pure" means the tree equals the target. Constants `-1`, `2` and `sin`, `cos` come from
`Trig.lean` through the embedding `Tree → T2` (`var ↦ x`).
Free-constant trees (leaves = real parameters) are stated on `eml` directly (`*_free`).
-/

open Complex
open scoped Real

noncomputable section

namespace Eml

inductive T2
  | one : T2
  | x : T2
  | y : T2
  | node : T2 → T2 → T2
  deriving Repr

namespace T2

def eval : T2 → ℂ → ℂ → ℂ
  | one, _, _ => 1
  | x, p, _ => p
  | y, _, q => q
  | node l r, p, q => eml (l.eval p q) (r.eval p q)

def depth : T2 → ℕ
  | one => 0
  | x => 0
  | y => 0
  | node l r => max l.depth r.depth + 1

def K : T2 → ℕ
  | one => 1
  | x => 1
  | y => 1
  | node l r => l.K + r.K + 1

/-- One-variable trees of `Tree.lean` / `Trig.lean` as `T2` (`var ↦ x`). -/
def ofTree : Tree → T2
  | .one => one
  | .var => x
  | .node l r => node (ofTree l) (ofTree r)

@[simp] lemma eval_one' (p q : ℂ) : one.eval p q = 1 := rfl
@[simp] lemma eval_x (p q : ℂ) : x.eval p q = p := rfl
@[simp] lemma eval_y (p q : ℂ) : y.eval p q = q := rfl

theorem eval_ofTree (t : Tree) (p q : ℂ) : (ofTree t).eval p q = t.eval p := by
  induction t with
  | one => rfl
  | var => rfl
  | node l r hl hr => simp only [ofTree, eval, Tree.eval_node, hl, hr]

theorem depth_ofTree (t : Tree) : (ofTree t).depth = t.depth := by
  induction t with
  | one => rfl
  | var => rfl
  | node l r hl hr => simp only [ofTree, depth, Tree.depth, hl, hr]

/-! ## Combinators (same trees as `Tree.lean`, `Trig.lean`) -/

def expT (T : T2) : T2 := node T one
def lnT (T : T2) : T2 := node one (node (node one T) one)
def eeDivT (T : T2) : T2 := node (node one T) one
def expESubT (T : T2) : T2 := node (node one (expT T)) one
def subT (S T : T2) : T2 := node (lnT S) (expT T)
def negT (T : T2) : T2 := subT (node one (expT T)) (node one one)
def mulT (S T : T2) : T2 := node (node one (node (node (lnT (node one T)) S) one)) one
def divT (S T : T2) : T2 := node (node (lnT (node one T)) (eeDivT S)) one
def addT (S T : T2) : T2 := subT S (negT T)
/-- `S + T - e` (the depth-4 adder of `Atlas.lean`). -/
def add4T (S T : T2) : T2 := node (lnT S) (expESubT T)
def m1T : T2 := ofTree Tree.minusOneT
def twoT : T2 := ofTree Tree.twoT
/-- `exp S + 1 = eml(S, exp(-1))` -/
def onePlusExpT (S : T2) : T2 := node S (expT m1T)
def sqT (S : T2) : T2 := mulT S S
/-- `S^A = exp(ln S · A)` -/
def powT (S A : T2) : T2 := expT (mulT (lnT S) A)
/-- `√S = exp(ln S / 2)` -/
def sqrtT (S : T2) : T2 := expT (divT (lnT S) twoT)

section
variable (S T : T2) (p q : ℂ)

lemma strip (r : ℝ) : -π < (r : ℂ).im ∧ (r : ℂ).im < π := by simp [Real.pi_pos]

theorem eval_lnT (h : (S.eval p q).arg ≠ π) : (lnT S).eval p q = log (S.eval p q) :=
  ln_tree _ h

theorem eval_eeDivT (h : S.eval p q ≠ 0) : (eeDivT S).eval p q = exp E / S.eval p q :=
  ee_div _ h

theorem eval_expESubT (r : ℝ) (h : S.eval p q = r) :
    (expESubT S).eval p q = exp E * exp (-(r : ℂ)) := by
  show eml (eml 1 (eml (S.eval p q) 1)) 1 = _
  rw [h]; exact ee_mul_exp_neg _ (strip r).1 (strip r).2.le

theorem eval_subT (hS : S.eval p q ≠ 0) (h1 : -π < (T.eval p q).im) (h2 : (T.eval p q).im ≤ π) :
    (subT S T).eval p q = S.eval p q - T.eval p q := sub_tree _ _ hS h1 h2

theorem eval_negT (h1 : -π < (T.eval p q).im) (h2 : (T.eval p q).im ≤ π) (he : T.eval p q ≠ E) :
    (negT T).eval p q = -T.eval p q := neg_tree _ h1 h2 he

theorem eval_mulT (hS : S.eval p q ≠ 0) (hT : T.eval p q ≠ 0) (he : T.eval p q ≠ exp E) :
    (mulT S T).eval p q = S.eval p q * T.eval p q := mul_tree _ _ hS hT he

theorem eval_divT (hS : S.eval p q ≠ 0) (hT : T.eval p q ≠ 0) (he : T.eval p q ≠ exp E) :
    (divT S T).eval p q = S.eval p q / T.eval p q := div_tree _ _ hS hT he

theorem eval_addT (hS : S.eval p q ≠ 0) (h1 : -π < (T.eval p q).im) (h2 : (T.eval p q).im < π)
    (he : T.eval p q ≠ E) : (addT S T).eval p q = S.eval p q + T.eval p q := add_tree _ _ hS h1 h2 he

theorem eval_add4T (hS : S.eval p q ≠ 0) (h1 : -π < (T.eval p q).im) (h2 : (T.eval p q).im < π) :
    (add4T S T).eval p q = S.eval p q + T.eval p q - E := add_tree_depth4 _ _ hS h1 h2

theorem eval_m1T : m1T.eval p q = -1 := by rw [m1T, eval_ofTree, Tree.eval_minusOne]
theorem eval_twoT : twoT.eval p q = 2 := by rw [twoT, eval_ofTree, Tree.eval_two]

theorem eval_onePlusExpT : (onePlusExpT S).eval p q = exp (S.eval p q) + 1 := by
  show eml (S.eval p q) (eml (m1T.eval p q) 1) = _
  rw [eval_m1T, eml_x_one, eml_def, log_exp (by simp [Real.pi_pos]) (by simp [Real.pi_pos.le])]; ring

end

/-! ## Real-valued facts used as side conditions -/

lemma ofReal_ne_E (r : ℝ) (h : r ≠ Real.exp 1) : (r : ℂ) ≠ E := by
  rw [Tree.E_eq]; exact_mod_cast h

lemma ofReal_ne_expE (r : ℝ) (h : r ≠ Real.exp (Real.exp 1)) : (r : ℂ) ≠ exp E := by
  rw [Tree.expE_eq]; exact_mod_cast h

lemma arg_pos (r : ℝ) (h : 0 < r) : (r : ℂ).arg ≠ π := by
  rw [arg_ofReal_of_nonneg h.le]; exact Real.pi_pos.ne

/-- Generic square: `S·S`, for a real value `s ≠ 0, e^e`. -/
theorem eval_sqT (S : T2) (p q : ℂ) (s : ℝ) (h : S.eval p q = s) (h0 : s ≠ 0)
    (he : s ≠ Real.exp (Real.exp 1)) : (sqT S).eval p q = ((s ^ 2 : ℝ) : ℂ) := by
  rw [sqT, eval_mulT _ _ _ _ (by rw [h]; exact_mod_cast h0) (by rw [h]; exact_mod_cast h0)
    (by rw [h]; exact ofReal_ne_expE s he), h]; push_cast; ring

/-- Generic power `s^a = exp(ln s · a)`, for real `s > 0`, `s ≠ 1`, `a ≠ 0, e^e`. -/
theorem eval_powT (S A : T2) (p q : ℂ) (s a : ℝ) (hS : S.eval p q = s) (hA : A.eval p q = a)
    (hs : 0 < s) (hs1 : s ≠ 1) (ha : a ≠ 0) (hae : a ≠ Real.exp (Real.exp 1)) :
    (powT S A).eval p q = ((s ^ a : ℝ) : ℂ) := by
  have hl : (lnT S).eval p q = ((Real.log s : ℝ) : ℂ) := by
    rw [eval_lnT _ _ _ (by rw [hS]; exact arg_pos s hs), hS, ofReal_log hs.le]
  have hl0 : Real.log s ≠ 0 := fun h => hs1 (Real.eq_one_of_pos_of_log_eq_zero hs h)
  show eml ((mulT (lnT S) A).eval p q) 1 = _
  rw [eml_x_one, eval_mulT _ _ _ _ (by rw [hl]; exact_mod_cast hl0) (by rw [hA]; exact_mod_cast ha)
    (by rw [hA]; exact ofReal_ne_expE a hae), hl, hA, Real.rpow_def_of_pos hs]; push_cast [ofReal_exp]; rfl

/-- Generic square root `√s = exp(ln s / 2)`, for real `s > 0`, `s ≠ 1`. -/
theorem eval_sqrtT (S : T2) (p q : ℂ) (s : ℝ) (hS : S.eval p q = s) (hs : 0 < s) (hs1 : s ≠ 1) :
    (sqrtT S).eval p q = ((Real.sqrt s : ℝ) : ℂ) := by
  have hl : (lnT S).eval p q = ((Real.log s : ℝ) : ℂ) := by
    rw [eval_lnT _ _ _ (by rw [hS]; exact arg_pos s hs), hS, ofReal_log hs.le]
  have hl0 : Real.log s ≠ 0 := fun h => hs1 (Real.eq_one_of_pos_of_log_eq_zero hs h)
  show eml ((divT (lnT S) twoT).eval p q) 1 = _
  rw [eml_x_one, eval_divT _ _ _ _ (by rw [hl]; exact_mod_cast hl0) (by rw [eval_twoT]; norm_num)
    (by rw [eval_twoT]; exact Tree.two_ne_expE), hl, eval_twoT, Real.sqrt_eq_rpow,
    Real.rpow_def_of_pos hs]; push_cast [ofReal_exp]; ring_nf

/-! ## The targets -/

/-- `x³ = (x·x)·x`. -/
def cubeT : T2 := mulT (sqT x) x
theorem eval_cube (a b : ℝ) (h0 : a ≠ 0) (he : a ≠ Real.exp (Real.exp 1)) :
    cubeT.eval a b = ((a ^ 3 : ℝ) : ℂ) := by
  have hs := eval_sqT x a b a rfl h0 he
  rw [cubeT, eval_mulT _ _ _ _ (by rw [hs]; exact_mod_cast pow_ne_zero 2 h0) (by rw [eval_x]; exact_mod_cast h0)
    (by rw [eval_x]; exact ofReal_ne_expE a he), hs, eval_x]; push_cast; ring

/-- `x^y = exp(ln x · y)`. -/
theorem eval_rpow (a b : ℝ) (ha : 0 < a) (ha1 : a ≠ 1) (hb : b ≠ 0) (hbe : b ≠ Real.exp (Real.exp 1)) :
    (powT x y).eval a b = ((a ^ b : ℝ) : ℂ) := eval_powT x y a b a b rfl rfl ha ha1 hb hbe

/-- Monomial `x^α · y^β` with exponents given by constant trees `A`, `B` (any coefficient `c` is the
affine `b`). -/
def monoT (A B : T2) : T2 := mulT (powT x A) (powT y B)
theorem eval_mono (A B : T2) (a b α β : ℝ) (hA : A.eval a b = α) (hB : B.eval a b = β)
    (ha : 0 < a) (ha1 : a ≠ 1) (hb : 0 < b) (hb1 : b ≠ 1) (hα : α ≠ 0) (hαe : α ≠ Real.exp (Real.exp 1))
    (hβ : β ≠ 0) (hβe : β ≠ Real.exp (Real.exp 1)) (hyb : b ^ β ≠ Real.exp (Real.exp 1)) :
    (monoT A B).eval a b = ((a ^ α * b ^ β : ℝ) : ℂ) := by
  have h1 := eval_powT x A a b a α rfl hA ha ha1 hα hαe
  have h2 := eval_powT y B a b b β rfl hB hb hb1 hβ hβe
  rw [monoT, eval_mulT _ _ _ _ (by rw [h1]; exact_mod_cast (Real.rpow_pos_of_pos ha α).ne')
    (by rw [h2]; exact_mod_cast (Real.rpow_pos_of_pos hb β).ne') (by rw [h2]; exact ofReal_ne_expE _ hyb),
    h1, h2]; push_cast; ring

/-- `√x`. -/
theorem eval_sqrt (a b : ℝ) (ha : 0 < a) (ha1 : a ≠ 1) : (sqrtT x).eval a b = ((Real.sqrt a : ℝ) : ℂ) :=
  eval_sqrtT x a b a rfl ha ha1

/-- `e^e · e^{-x²}` (affine). -/
def gaussT : T2 := expESubT (sqT x)
theorem eval_gauss (a b : ℝ) (h0 : a ≠ 0) (he : a ≠ Real.exp (Real.exp 1)) :
    gaussT.eval a b = ((Real.exp (Real.exp 1) * Real.exp (-a ^ 2) : ℝ) : ℂ) := by
  rw [gaussT, eval_expESubT _ _ _ (a ^ 2) (eval_sqT x a b a rfl h0 he), Tree.E_eq]
  push_cast [ofReal_exp]; ring_nf

/-- `e^{-x²}` (pure). -/
def gaussPureT : T2 := expT (negT (sqT x))
theorem eval_gaussPure (a b : ℝ) (h0 : a ≠ 0) (he : a ≠ Real.exp (Real.exp 1)) (h2 : a ^ 2 ≠ Real.exp 1) :
    gaussPureT.eval a b = ((Real.exp (-a ^ 2) : ℝ) : ℂ) := by
  have hs := eval_sqT x a b a rfl h0 he
  show eml ((negT (sqT x)).eval a b) 1 = _
  rw [eml_x_one, eval_negT _ _ _ (by rw [hs]; exact (strip _).1) (by rw [hs]; exact (strip _).2.le)
    (by rw [hs]; exact ofReal_ne_E _ h2), hs]; push_cast [ofReal_exp]; rfl

/-- `e^e / (1 + e^x)`, so `logistic x = 1 - e^{-e}·T` (affine). -/
def logisticT : T2 := eeDivT (onePlusExpT x)
theorem eval_logistic (a b : ℝ) :
    logisticT.eval a b = ((Real.exp (Real.exp 1) * (1 - 1 / (1 + Real.exp (-a))) : ℝ) : ℂ) := by
  have hpos : 0 < Real.exp a + 1 := by positivity
  rw [logisticT, eval_eeDivT _ _ _ (by rw [eval_onePlusExpT, eval_x]; exact_mod_cast hpos.ne'),
    eval_onePlusExpT, Tree.expE_eq, eval_x]
  rw [← ofReal_exp, ← ofReal_one, ← ofReal_add, ← ofReal_div]; congr 1
  rw [Real.exp_neg]; field_simp; ring

theorem eval_negX (a b : ℝ) (he : a ≠ Real.exp 1) : (negT x).eval a b = ((-a : ℝ) : ℂ) := by
  rw [eval_negT _ _ _ (by rw [eval_x]; exact (strip a).1) (by rw [eval_x]; exact (strip a).2.le)
    (by rw [eval_x]; exact ofReal_ne_E a he), eval_x]; push_cast; rfl

/-- `2x = x - (-x)`. -/
def twoXT : T2 := subT x (negT x)
/-- `e^e / (1 + e^{2x})`, so `tanh x = 1 - 2e^{-e}·T` (affine). -/
def tanhT : T2 := eeDivT (onePlusExpT twoXT)
theorem eval_tanh (a b : ℝ) (h0 : a ≠ 0) (he : a ≠ Real.exp 1) :
    tanhT.eval a b = ((Real.exp (Real.exp 1) * (1 - Real.tanh a) / 2 : ℝ) : ℂ) := by
  have h2 : twoXT.eval a b = ((2 * a : ℝ) : ℂ) := by
    have hn := eval_negX a b he
    rw [twoXT, eval_subT _ _ _ _ (by rw [eval_x]; exact_mod_cast h0) (by rw [hn]; exact (strip _).1)
      (by rw [hn]; exact (strip _).2.le), hn]; simp only [eval]; push_cast; ring
  have hpos : 0 < Real.exp (2 * a) + 1 := by positivity
  rw [tanhT, eval_eeDivT _ _ _ (by rw [eval_onePlusExpT, h2]; exact_mod_cast hpos.ne'),
    eval_onePlusExpT, h2, Tree.expE_eq, ← ofReal_exp, ← ofReal_one, ← ofReal_add, ← ofReal_div]
  congr 1
  have h1 : Real.exp (2 * a) = Real.exp a * Real.exp a := by rw [← Real.exp_add]; ring_nf
  have h3 : Real.exp (-a) = (Real.exp a)⁻¹ := Real.exp_neg a
  have hx := Real.exp_pos a
  rw [Real.tanh_eq, h1, h3]; field_simp; ring

/-- Michaelis–Menten with `K` given by any constant tree `c` (value `K > 0`):
`e^e / (K + x)`, so `x/(K+x) = 1 - K e^{-e}·T` (affine). With `c = 1`: `x/(1+x)`. -/
def mmT (c : T2) : T2 := eeDivT (subT c (negT x))
theorem eval_mm (c : T2) (a b K : ℝ) (hc : c.eval a b = K) (hK : 0 < K) (ha : 0 < a)
    (he : a ≠ Real.exp 1) :
    (mmT c).eval a b = ((Real.exp (Real.exp 1) / K * (1 - a / (K + a)) : ℝ) : ℂ) := by
  have hn := eval_negX a b he
  have hs : (subT c (negT x)).eval a b = ((K + a : ℝ) : ℂ) := by
    rw [eval_subT _ _ _ _ (by rw [hc]; exact_mod_cast hK.ne') (by rw [hn]; exact (strip _).1)
      (by rw [hn]; exact (strip _).2.le), hn, hc]; push_cast; ring
  rw [mmT, eval_eeDivT _ _ _ (by rw [hs]; exact_mod_cast (by linarith : K + a ≠ 0)), hs,
    Tree.expE_eq, ← ofReal_div]
  congr 1; have : K + a ≠ 0 := by linarith
  field_simp; ring

/-- Hill, `n = 2`, `K = 1`: `e^e / (1 + x²)`, so `x²/(1+x²) = 1 - e^{-e}·T` (affine). -/
def hillT : T2 := eeDivT (subT (sqT x) m1T)
theorem eval_hill (a b : ℝ) (h0 : a ≠ 0) (he : a ≠ Real.exp (Real.exp 1)) :
    hillT.eval a b = ((Real.exp (Real.exp 1) * (1 - a ^ 2 / (1 + a ^ 2)) : ℝ) : ℂ) := by
  have hs := eval_sqT x a b a rfl h0 he
  have hp : (0 : ℝ) < 1 + a ^ 2 := by positivity
  have h1 : (subT (sqT x) m1T).eval a b = ((1 + a ^ 2 : ℝ) : ℂ) := by
    rw [eval_subT _ _ _ _ (by rw [hs]; exact_mod_cast pow_ne_zero 2 h0)
      (by rw [eval_m1T]; simp [Real.pi_pos]) (by rw [eval_m1T]; simp [Real.pi_pos.le]), hs, eval_m1T]
    push_cast; ring
  rw [hillT, eval_eeDivT _ _ _ (by rw [h1]; exact_mod_cast hp.ne'), h1, Tree.expE_eq, ← ofReal_div]
  congr 1; field_simp; ring

/-- `x² + y² - e` (affine, depth 12). -/
def sumSq4T : T2 := add4T (sqT x) (sqT y)
theorem eval_sumSq4 (a b : ℝ) (ha : a ≠ 0) (hae : a ≠ Real.exp (Real.exp 1)) (hb : b ≠ 0)
    (hbe : b ≠ Real.exp (Real.exp 1)) :
    sumSq4T.eval a b = ((a ^ 2 + b ^ 2 - Real.exp 1 : ℝ) : ℂ) := by
  have h1 := eval_sqT x a b a rfl ha hae
  have h2 := eval_sqT y a b b rfl hb hbe
  rw [sumSq4T, eval_add4T _ _ _ _ (by rw [h1]; exact_mod_cast pow_ne_zero 2 ha)
    (by rw [h2]; exact (strip _).1) (by rw [h2]; exact (strip _).2), h1, h2, Tree.E_eq]; push_cast; ring

/-- `x² + y²` (pure, depth 16). -/
def sumSqT : T2 := addT (sqT x) (sqT y)
theorem eval_sumSq (a b : ℝ) (ha : a ≠ 0) (hae : a ≠ Real.exp (Real.exp 1)) (hb : b ≠ 0)
    (hbe : b ≠ Real.exp (Real.exp 1)) (hb2 : b ^ 2 ≠ Real.exp 1) :
    sumSqT.eval a b = ((a ^ 2 + b ^ 2 : ℝ) : ℂ) := by
  have h1 := eval_sqT x a b a rfl ha hae
  have h2 := eval_sqT y a b b rfl hb hbe
  rw [sumSqT, eval_addT _ _ _ _ (by rw [h1]; exact_mod_cast pow_ne_zero 2 ha)
    (by rw [h2]; exact (strip _).1) (by rw [h2]; exact (strip _).2) (by rw [h2]; exact ofReal_ne_E _ hb2),
    h1, h2]; push_cast; ring

/-- `√(x² + y²)` (pure). -/
def normT : T2 := sqrtT sumSqT
theorem eval_norm (a b : ℝ) (ha : a ≠ 0) (hae : a ≠ Real.exp (Real.exp 1)) (hb : b ≠ 0)
    (hbe : b ≠ Real.exp (Real.exp 1)) (hb2 : b ^ 2 ≠ Real.exp 1) (h1 : a ^ 2 + b ^ 2 ≠ 1) :
    normT.eval a b = ((Real.sqrt (a ^ 2 + b ^ 2) : ℝ) : ℂ) :=
  eval_sqrtT _ a b _ (eval_sumSq a b ha hae hb hbe hb2) (by positivity) h1

/-- `e^e / √(1 - x²)` (affine), for `0 < |x| < 1`. -/
def arcsinDT : T2 := eeDivT (sqrtT (subT one (sqT x)))
theorem eval_arcsinD (a b : ℝ) (h0 : a ≠ 0) (h1 : a ^ 2 < 1) :
    arcsinDT.eval a b = ((Real.exp (Real.exp 1) * (1 / Real.sqrt (1 - a ^ 2)) : ℝ) : ℂ) := by
  have he : a ≠ Real.exp (Real.exp 1) := by
    intro h; have := Tree.two_lt_expE; nlinarith
  have hs := eval_sqT x a b a rfl h0 he
  have hd : (subT one (sqT x)).eval a b = ((1 - a ^ 2 : ℝ) : ℂ) := by
    rw [eval_subT _ _ _ _ (by simp [eval]) (by rw [hs]; exact (strip _).1) (by rw [hs]; exact (strip _).2.le),
      hs]; simp [eval]
  have hq := eval_sqrtT _ a b _ hd (by linarith) (by intro h; apply h0; nlinarith)
  have hp : 0 < Real.sqrt (1 - a ^ 2) := Real.sqrt_pos.mpr (by linarith)
  rw [arcsinDT, eval_eeDivT _ _ _ (by rw [hq]; exact_mod_cast hp.ne'), hq, Tree.expE_eq, ← ofReal_div]
  congr 1; field_simp

/-- Log link for `1/√(1-x²)`: `log y = -½ · ln(1 - x²)`, one tree of depth 13. -/
theorem eval_log1mSq (a b : ℝ) (h0 : a ≠ 0) (h1 : a ^ 2 < 1) :
    (lnT (subT one (sqT x))).eval a b = ((Real.log (1 - a ^ 2) : ℝ) : ℂ) := by
  have he : a ≠ Real.exp (Real.exp 1) := by
    intro h; have := Tree.two_lt_expE; nlinarith
  have hs := eval_sqT x a b a rfl h0 he
  have hd : (subT one (sqT x)).eval a b = ((1 - a ^ 2 : ℝ) : ℂ) := by
    rw [eval_subT _ _ _ _ (by simp [eval]) (by rw [hs]; exact (strip _).1) (by rw [hs]; exact (strip _).2.le),
      hs]; simp [eval]
  rw [eval_lnT _ _ _ (by rw [hd]; exact arg_pos _ (by linarith)), hd, ofReal_log (by linarith)]

/-! ## Free constants: leaves may be real parameters `c` (stated on `eml` directly) -/

/-- `eml(S, eml(c,1)) = exp S - c` for a real constant leaf `c` (depth of `S` + 1). -/
theorem expSubConst_free (s c : ℂ) (hc : c.im = 0) : eml s (eml c 1) = exp s - c := by
  rw [eml_x_one, eml_def, log_exp (by rw [hc]; linarith [Real.pi_pos]) (by rw [hc]; exact Real.pi_pos.le)]

/-- `x + K` at depth 4 with two constant leaves: `eml(c₂, eml(eml(c₁, eml(x,1)), 1)) = e^{c₂} - e^{c₁} + x`. -/
theorem addConst_free (a c₁ c₂ : ℝ) :
    eml c₂ (eml (eml c₁ (eml a 1)) 1) = ((Real.exp c₂ - Real.exp c₁ + a : ℝ) : ℂ) := by
  have h1 : eml c₁ (eml a 1) = ((Real.exp c₁ - a : ℝ) : ℂ) := by
    rw [eml_x_one, eml_def, log_exp (strip a).1 (strip a).2.le]; push_cast [ofReal_exp]; ring
  rw [h1, eml_x_one, eml_def, log_exp (strip _).1 (strip _).2.le]; push_cast [ofReal_exp]; ring

/-- **Michaelis–Menten with free constants, depth 6**: `e^e / (K + x)` with `K = e^{c₂} - e^{c₁}`. -/
theorem mm_free (a c₁ c₂ : ℝ) (h : 0 < Real.exp c₂ - Real.exp c₁ + a) :
    eml (eml 1 (eml c₂ (eml (eml c₁ (eml a 1)) 1))) 1 =
      ((Real.exp (Real.exp 1) / (Real.exp c₂ - Real.exp c₁ + a) : ℝ) : ℂ) := by
  rw [addConst_free, ee_div _ (by exact_mod_cast h.ne'), Tree.expE_eq]; push_cast; rfl

/-- **Logistic with one free constant, depth 4**: `e^e / (e^x + 1)` using the leaf `c = -1`. -/
theorem logistic_free (a : ℝ) :
    eml (eml 1 (eml a (eml ((-1 : ℝ) : ℂ) 1))) 1 =
      ((Real.exp (Real.exp 1) * (1 - 1 / (1 + Real.exp (-a))) : ℝ) : ℂ) := by
  have hpos : 0 < Real.exp a + 1 := by positivity
  have h : exp (a : ℂ) - ((-1 : ℝ) : ℂ) = ((Real.exp a + 1 : ℝ) : ℂ) := by push_cast [ofReal_exp]; ring
  rw [expSubConst_free _ _ (by simp), h, ee_div _ (by exact_mod_cast hpos.ne'), Tree.expE_eq, ← ofReal_div]
  congr 1; rw [Real.exp_neg]; field_simp; ring

/-! ## Depths (and leaf counts `K`), computed -/

/-- Depths of the trees above, in the order of `notes/depth_table.md`. -/
def depthTable : List (String × ℕ) :=
  [("x = e - eSub (affine)", (node one (expT x)).depth), ("x pure (ln exp)", (lnT (expT x)).depth),
   ("-x pure", (negT x).depth), ("1/x affine", (eeDivT x).depth),
   ("1/x pure", (ofTree (Tree.invT .var)).depth), ("x^2", (sqT x).depth), ("x^3", cubeT.depth),
   ("sqrt x", (sqrtT x).depth), ("x*y", (mulT x y).depth), ("x/y", (divT x y).depth),
   ("x+y affine", (add4T x y).depth), ("x+y pure", (addT x y).depth), ("x-y", (subT x y).depth),
   ("x^y", (powT x y).depth), ("exp x", (expT x).depth), ("exp(-x) affine", (expESubT x).depth),
   ("exp(-x) pure", (expT (negT x)).depth), ("ln x pure", (lnT x).depth),
   ("exp(-x^2) affine", gaussT.depth), ("exp(-x^2) pure", gaussPureT.depth),
   ("sin x", Tree.sinT.depth), ("cos x", Tree.cosT.depth), ("tanh affine", tanhT.depth),
   ("logistic affine", logisticT.depth), ("MM K=1 affine", (mmT one).depth),
   ("Hill n=2 K=1 affine", hillT.depth), ("x^2+y^2 affine", sumSq4T.depth),
   ("x^2+y^2 pure", sumSqT.depth), ("sqrt(x^2+y^2)", normT.depth),
   ("1/sqrt(1-x^2) affine", arcsinDT.depth), ("x^2*y^2 (mono, A=B=2)", (monoT twoT twoT).depth),
   ("log-link 1/sqrt(1-x^2)", (lnT (subT one (sqT x))).depth),
   ("e^{ix}", Tree.expIT.depth), ("e^{-ix}", (Tree.invT Tree.expIT).depth), ("i", Tree.iT.depth),
   ("const 2", twoT.depth), ("const -1", m1T.depth)]

#eval depthTable

example : cubeT.depth = 12 := by decide
example : (sqrtT x).depth = 15 := by decide
example : (powT x y).depth = 9 := by decide
example : gaussT.depth = 11 := by decide
example : tanhT.depth = 11 := by decide
example : logisticT.depth = 10 := by decide
example : (mmT one).depth = 10 := by decide
example : hillT.depth = 14 := by decide
example : sumSq4T.depth = 12 := by decide
example : normT.depth = 24 := by decide
example : arcsinDT.depth = 20 := by decide

end T2
end Eml
