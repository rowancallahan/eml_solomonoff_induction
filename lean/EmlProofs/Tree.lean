import EmlProofs.Arith

/-!
# EML trees, their denotation, regression families, and certified rewrite rules

`Tree` is the grammar `S → 1 | x | eml(S, S)` used by the symbolic-regression model
(`eml_svi.py`): every slot is a subtree, the input `x`, or the constant `1`, and the
model's output is `a + b · tree(x)` with real `a, b`.
-/

open Complex
open scoped Real

noncomputable section

namespace Eml

inductive Tree
  | one : Tree
  | var : Tree
  | node : Tree → Tree → Tree
  deriving DecidableEq, Repr

namespace Tree

/-- Denotation: the exact function `ℂ → ℂ` computed by a tree. -/
def eval : Tree → ℂ → ℂ
  | one, _ => 1
  | var, x => x
  | node l r, x => eml (l.eval x) (r.eval x)

@[simp] lemma eval_one (x : ℂ) : one.eval x = 1 := rfl
@[simp] lemma eval_var (x : ℂ) : var.eval x = x := rfl
@[simp] lemma eval_node (l r : Tree) (x : ℂ) : (node l r).eval x = eml (l.eval x) (r.eval x) := rfl

/-- Leaf count + node count = RPN length `K` used in the paper. -/
def K : Tree → ℕ
  | one => 1
  | var => 1
  | node l r => l.K + r.K + 1

def depth : Tree → ℕ
  | one => 0
  | var => 0
  | node l r => max l.depth r.depth + 1

/-! ## Named trees (compact keys as in `notes/lean_table.md`) -/

/-- `exp T = eml(T, 1)` -/
def expT (T : Tree) : Tree := node T one
/-- `ln T = eml(1, eml(eml(1, T), 1))` -/
def lnT (T : Tree) : Tree := node one (node (node one T) one)
/-- `e - T = eml(1, eml(T, 1))` -/
def eSubT (T : Tree) : Tree := node one (expT T)
/-- `e^e / T = eml(eml(1, T), 1)` -/
def eeDivT (T : Tree) : Tree := node (node one T) one
/-- `exp(e - T) = eml(eml(1, eml(T, 1)), 1)` -/
def expESubT (T : Tree) : Tree := node (eSubT T) one
/-- the constant `e = eml(1, 1)` -/
def eT : Tree := node one one
/-- the constant `0 = ln 1` (K = 7) -/
def zeroT : Tree := lnT one
/-- `x² = eml(eml(1, eml(eml(ln(eml(1, x)), x), 1)), 1)` (K = 17) -/
def sqT : Tree := node (node one (node (node (lnT (node one var)) var) one)) one
/-- `x - 1 = eml(ln x, eml(1, 1))` (K = 11) -/
def subOneT : Tree := node (lnT var) eT

example : (lnT var).K = 7 := rfl
example : sqT.K = 17 := rfl
example : (lnT (expT var)).K = 9 := rfl

/-! ## Denotations of the named trees -/

lemma real_strip (x : ℝ) : -π < (x : ℂ).im ∧ (x : ℂ).im ≤ π := by
  simp [Real.pi_pos, Real.pi_pos.le]

lemma E_eq : E = ((Real.exp 1 : ℝ) : ℂ) := by simp [E, ofReal_exp]

theorem eval_eSub_var (x : ℝ) : (eSubT var).eval x = ((Real.exp 1 - x : ℝ) : ℂ) := by
  simp only [eSubT, expT, eval_node, eval_one, eval_var]
  rw [e_sub_real, E_eq]; push_cast; ring

theorem eval_exp_var (x : ℝ) : (expT var).eval x = ((Real.exp x : ℝ) : ℂ) := by
  simp [expT, eml_x_one, ofReal_exp]

theorem eval_expESub_var (x : ℝ) :
    (expESubT var).eval x = ((Real.exp (Real.exp 1) * Real.exp (-x) : ℝ) : ℂ) := by
  simp only [expESubT, eSubT, expT, eval_node, eval_one, eval_var]
  rw [ee_mul_exp_neg _ (real_strip x).1 (real_strip x).2, E_eq]; push_cast [ofReal_exp]; ring

theorem eval_eeDiv_var (x : ℝ) (hx : x ≠ 0) :
    (eeDivT var).eval x = ((Real.exp (Real.exp 1) * x⁻¹ : ℝ) : ℂ) := by
  simp only [eeDivT, eval_node, eval_one, eval_var]
  rw [ee_div _ (by exact_mod_cast hx), E_eq]; push_cast [ofReal_exp]; ring

theorem eval_ln_var (x : ℝ) (hx : 0 < x) : (lnT var).eval x = ((Real.log x : ℝ) : ℂ) := by
  simp only [lnT, eval_node, eval_one, eval_var]; exact ln_tree_real x hx

theorem eval_id9 (x : ℝ) : (lnT (expT var)).eval x = (x : ℂ) := by
  simp only [lnT, expT, eval_node, eval_one, eval_var]
  exact ln_exp_tree x (by simp [Real.pi_pos]) (by simp [Real.pi_pos])

theorem eval_subOne_var (x : ℝ) (hx : x ≠ 0) : subOneT.eval x = ((x - 1 : ℝ) : ℂ) := by
  simp only [subOneT, eT, lnT, eval_node, eval_one, eval_var]
  rw [sub_one_tree _ (by exact_mod_cast hx)]; push_cast; ring

theorem eval_sq_var (x : ℝ) (hx : x ≠ 0) (hee : x ≠ Real.exp (Real.exp 1)) :
    sqT.eval x = ((x ^ 2 : ℝ) : ℂ) := by
  simp only [sqT, lnT, eval_node, eval_one, eval_var]
  rw [sq_tree _ (by exact_mod_cast hx) (by rw [E_eq, ← ofReal_exp]; exact_mod_cast hee)]
  push_cast; ring

/-! ## Regression families

`family D T` is the set of functions `D → ℂ` the model `a + b · T(x)` can express with
real coefficients `a, b`.  The theorems below identify it, exactly, with a classical
regression family. -/

/-- The regression family of a tree over a domain `D ⊆ ℝ`. -/
def family (D : Set ℝ) (T : Tree) : Set (D → ℂ) :=
  Set.range fun p : ℝ × ℝ => fun x : D => (p.1 : ℂ) + p.2 * T.eval (x : ℝ)

/-- The classical family `{c + d · g(x)}` (linear regression on the feature `g`). -/
def linFamily (D : Set ℝ) (g : ℝ → ℝ) : Set (D → ℂ) :=
  Set.range fun p : ℝ × ℝ => fun x : D => ((p.1 + p.2 * g x : ℝ) : ℂ)

/-- Generic transfer: if `T(x) = α + β g(x)` on `D` with `β ≠ 0`, the tree's regression
family is exactly the linear family on the feature `g`. -/
theorem family_eq_linFamily (D : Set ℝ) (T : Tree) (g : ℝ → ℝ) (α β : ℝ) (hβ : β ≠ 0)
    (h : ∀ x ∈ D, T.eval x = ((α + β * g x : ℝ) : ℂ)) :
    family D T = linFamily D g := by
  ext f; constructor
  · rintro ⟨⟨a, b⟩, rfl⟩
    refine ⟨(a + b * α, b * β), ?_⟩
    funext x; simp only; rw [h x x.2]; push_cast; ring
  · rintro ⟨⟨c, d⟩, rfl⟩
    refine ⟨(c - d / β * α, d / β), ?_⟩
    funext x; simp only; rw [h x x.2]; push_cast
    field_simp; ring

/-- **Linear regression.** `{a + b·(e - x)}` = all affine functions of `x`, on all of `ℝ`
(tree `eml(1, eml(x, 1))`, K = 5). -/
theorem family_eSub : family Set.univ (eSubT var) = linFamily Set.univ id :=
  family_eq_linFamily _ _ _ (Real.exp 1) (-1) (by norm_num)
    (fun x _ => by rw [eval_eSub_var]; simp; ring)

/-- **Linear regression** again, via the K = 9 identity tree `eml(1, eml(eml(1, eml(x,1)), 1))`. -/
theorem family_id9 : family Set.univ (lnT (expT var)) = linFamily Set.univ id :=
  family_eq_linFamily _ _ _ 0 1 one_ne_zero (fun x _ => by rw [eval_id9]; simp)

/-- **Exponential regression / log-link mean** `{a + b eˣ}` (tree `eml(x, 1)`, K = 3). -/
theorem family_exp : family Set.univ (expT var) = linFamily Set.univ Real.exp :=
  family_eq_linFamily _ _ _ 0 1 one_ne_zero (fun x _ => by rw [eval_exp_var]; simp)

/-- **Exponential decay** `{a + b e⁻ˣ}` (tree `eml(eml(1, eml(x, 1)), 1)`, K = 7). -/
theorem family_expNeg :
    family Set.univ (expESubT var) = linFamily Set.univ (fun x => Real.exp (-x)) :=
  family_eq_linFamily _ _ _ 0 (Real.exp (Real.exp 1)) (Real.exp_pos _).ne'
    (fun x _ => by rw [eval_expESub_var]; simp)

/-- **Inverse regression** `{a + b/x}` on `x ≠ 0` (tree `eml(eml(1, x), 1)`, K = 5). -/
theorem family_inv :
    family {x | x ≠ 0} (eeDivT var) = linFamily {x | x ≠ 0} (fun x => x⁻¹) :=
  family_eq_linFamily _ _ _ 0 (Real.exp (Real.exp 1)) (Real.exp_pos _).ne'
    (fun x hx => by rw [eval_eeDiv_var x hx]; simp)

/-- **Log regression** `{a + b ln x}` on `x > 0` (tree `eml(1, eml(eml(1, x), 1))`, K = 7). -/
theorem family_ln : family {x | 0 < x} (lnT var) = linFamily {x | 0 < x} Real.log :=
  family_eq_linFamily _ _ _ 0 1 one_ne_zero (fun x hx => by rw [eval_ln_var x hx]; simp)

/-- **Affine** via `x - 1` (K = 11) on `x ≠ 0`. -/
theorem family_subOne : family {x | x ≠ 0} subOneT = linFamily {x | x ≠ 0} id :=
  family_eq_linFamily _ _ _ (-1) 1 one_ne_zero
    (fun x hx => by rw [eval_subOne_var x hx]; simp; ring)

/-- **Quadratic (pure)** `{a + b x²}` (K = 17) on `x ∉ {0, e^e}`. -/
theorem family_sq :
    family {x | x ≠ 0 ∧ x ≠ Real.exp (Real.exp 1)} sqT =
      linFamily {x | x ≠ 0 ∧ x ≠ Real.exp (Real.exp 1)} (fun x => x ^ 2) :=
  family_eq_linFamily _ _ _ 0 1 one_ne_zero
    (fun x hx => by rw [eval_sq_var x hx.1 hx.2]; simp)

/-- Constant trees (no `x` leaf) give only the constant family. -/
def NoVar : Tree → Prop
  | one => True
  | var => False
  | node l r => NoVar l ∧ NoVar r

theorem eval_const_of_noVar : ∀ T : Tree, NoVar T → ∀ x y : ℂ, T.eval x = T.eval y
  | one, _, _, _ => rfl
  | var, h, _, _ => h.elim
  | node l r, ⟨hl, hr⟩, x, y => by
      simp only [eval_node]; rw [eval_const_of_noVar l hl x y, eval_const_of_noVar r hr x y]

/-! ## Certified rewrite rules and the quotient

`S ≈ T` (`EquivOn D`) means the two trees denote the same function on `D`.  Because the
denotation is compositional, this is a congruence, so trees can be quotiented and `node`
descends to the quotient.  Each rule below is a theorem `S ≈ T` (or an equation holding
under explicit side conditions on the subtree's value).

We do **not** claim the rules are complete: deciding equality of exp–log terms is open in
general (Richardson-type undecidability with `sin`/`|·|`; for exp–log constants it is tied
to Schanuel's conjecture). -/

def EquivOn (D : Set ℂ) (S T : Tree) : Prop := ∀ x ∈ D, S.eval x = T.eval x

/-- The positive reals as a subset of `ℂ`. -/
def posReals : Set ℂ := {z | ∃ r : ℝ, 0 < r ∧ z = r}

theorem equivOn_equivalence (D : Set ℂ) : Equivalence (EquivOn D) where
  refl _ _ _ := rfl
  symm h x hx := (h x hx).symm
  trans h₁ h₂ x hx := (h₁ x hx).trans (h₂ x hx)

/-- Congruence: equivalent subtrees can be swapped inside any node. -/
theorem EquivOn.node_congr {D : Set ℂ} {S S' T T' : Tree} (hS : EquivOn D S S')
    (hT : EquivOn D T T') : EquivOn D (node S T) (node S' T') := fun x hx => by
  simp only [eval_node, hS x hx, hT x hx]

def setoidOn (D : Set ℂ) : Setoid Tree := ⟨EquivOn D, equivOn_equivalence D⟩

/-- Trees modulo "same function on `D`". -/
def QTree (D : Set ℂ) := Quotient (setoidOn D)

/-- `node` on the quotient (well defined by `node_congr`). -/
def QTree.node {D : Set ℂ} : QTree D → QTree D → QTree D :=
  Quotient.map₂ Tree.node fun _ _ hS _ _ hT => EquivOn.node_congr hS hT

/-- The denotation descends to the quotient. -/
def QTree.eval {D : Set ℂ} (q : QTree D) (x : D) : ℂ :=
  Quotient.lift (s := setoidOn D) (fun T : Tree => T.eval x)
    (fun _ _ h => (h : EquivOn D _ _) x x.2) q

/-- **R1 (exp ∘ ln).** `eml(ln T, 1) = T` wherever `T(x) ≠ 0`. -/
theorem rule_exp_ln (T : Tree) (x : ℂ) (h : T.eval x ≠ 0) :
    (expT (lnT T)).eval x = T.eval x := by
  show eml (eml 1 (eml (eml 1 (T.eval x)) 1)) 1 = T.eval x
  rw [eml_x_one]; exact exp_ln_tree _ h

/-- **R2 (ln ∘ exp).** `ln(eml(T, 1)) = T` wherever `-π < im T(x) < π` (all real values). -/
theorem rule_ln_exp (T : Tree) (x : ℂ) (h1 : -π < (T.eval x).im) (h2 : (T.eval x).im < π) :
    (lnT (expT T)).eval x = T.eval x := by
  show eml 1 (eml (eml 1 (eml (T.eval x) 1)) 1) = T.eval x
  exact ln_exp_tree _ h1 h2

/-- **R3 (e - (e - T)).** `eml(1, eml(eml(1, eml(T,1)), 1))` — same as R2, read as
double reflection. Instance: the two K = 9 identity trees agree with `x` on `x > 0`. -/
theorem rule_id9_a : EquivOn posReals (lnT (expT var)) var := by
  rintro _ ⟨r, -, rfl⟩; exact eval_id9 r

theorem rule_id9_b : EquivOn posReals (expT (lnT var)) var := by
  rintro _ ⟨r, hr, rfl⟩; exact rule_exp_ln var r (by simpa using hr.ne')

/-- **R4 (shifted log).** For any tree `A` whose value is real at `x`,
`eml(A, eml(eml(A, T), 1)) = ln T` (when `arg T(x) ≠ π`): the `ln` tree is the case `A = 1`.
Instance (depth 4 vs depth 3): `eml(e, eml(eml(e, x), 1)) ≈ ln x` on `x > 0`. -/
theorem rule_shifted_log (A T : Tree) (x : ℂ) (hA : (A.eval x).im = 0)
    (hT : (T.eval x).arg ≠ π) :
    (node A (node (node A T) one)).eval x = log (T.eval x) := by
  simp only [eval_node, eval_one]
  set a := A.eval x; set t := T.eval x
  have him : (exp a - log t).im = -t.arg := by
    have : (exp a).im = 0 := by
      rw [exp_im, hA, Real.sin_zero, mul_zero]
    simp [this, log_im]
  have h1 : -π < (exp a - log t).im := by rw [him]; linarith [lt_of_le_of_ne (arg_le_pi t) hT]
  have h2 : (exp a - log t).im ≤ π := by rw [him]; linarith [neg_pi_lt_arg t]
  rw [eml_x_one, eml_def a, eml_def a, log_exp h1 h2]; ring

theorem rule_shifted_log_e : EquivOn posReals (node eT (node (node eT var) one)) (lnT var) := by
  rintro _ ⟨r, hr, rfl⟩
  have hA : (eT.eval (r : ℂ)).im = 0 := by simp [eT, eml_one_one, E_im]
  have hT : (var.eval (r : ℂ)).arg ≠ π := by
    simp [arg_ofReal_of_nonneg hr.le, Real.pi_pos.ne]
  rw [rule_shifted_log eT var _ hA hT]
  simp only [lnT, eval_node, eval_one, eval_var]
  rw [ln_tree _ (by simpa using hT)]

/-- **R5 (exp 0 = 1).** `eml(0, 1) ≈ 1` everywhere (K = 9 vs K = 1). -/
theorem rule_exp_zero : EquivOn Set.univ (expT zeroT) one := fun x _ => by
  simp only [expT, zeroT, lnT, eval_node, eval_one]; rw [zero_tree, eml_x_one, exp_zero]

/-- **R6 (three spellings of 0).** -/
theorem rule_zero_a : EquivOn Set.univ zeroT (node eT (node (node eT one) one)) := fun x _ => by
  have hA : (eT.eval x).im = 0 := by simp [eT, eml_one_one, E_im]
  rw [rule_shifted_log eT one x hA (by simp; exact Real.pi_pos.ne)]
  simp only [zeroT, lnT, eval_node, eval_one]; rw [zero_tree]; simp

theorem rule_zero_b : EquivOn Set.univ zeroT (node zeroT eT) := fun x _ => by
  simp only [zeroT, lnT, eT, eval_node, eval_one]
  rw [zero_tree, eml_one_one, eml_def, exp_zero, log_exp (by simp [Real.pi_pos])
    (by simp [Real.pi_pos.le]), sub_self]

/-- **R7 (Lean-junk-dependent, do NOT use numerically).** `eml(1, eml(1, eml(e, 1))) ≈ e`
holds in Lean only because `Complex.log 0 = 0`; with IEEE `ln 0 = -∞` the left side is `+∞`. -/
theorem rule_junk_e : EquivOn Set.univ (node one (node one (expT eT))) eT := fun x _ => by
  simp only [expT, eT, eval_node, eval_one]
  rw [eml_one_one, e_sub E (by simp [E_im, Real.pi_pos]) (by simp [E_im, Real.pi_pos.le]),
    sub_self, eml_def, log_zero, sub_zero]

/-- **R8 (commutativity of the multiplication tree).** Swapping the roles of `x`-subtrees
gives a different K = 17 tree with the same value: for subtrees `S, T` with nonzero values
not equal to `e^e`, `MUL(S, T) = MUL(T, S)`. -/
def mulT (S T : Tree) : Tree :=
  node (node one (node (node (lnT (node one T)) S) one)) one

theorem rule_mul_comm (S T : Tree) (x : ℂ) (hS : S.eval x ≠ 0) (hT : T.eval x ≠ 0)
    (hS' : S.eval x ≠ exp E) (hT' : T.eval x ≠ exp E) :
    (mulT S T).eval x = (mulT T S).eval x := by
  simp only [mulT, lnT, eval_node, eval_one]
  rw [mul_tree _ _ hS hT hT', mul_tree _ _ hT hS hS', mul_comm]

end Tree
end Eml
