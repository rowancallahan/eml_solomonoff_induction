import EmlProofs.Depth

/-!
# Complex weights and the leaves `i`, `c`: shallow EML identities (`notes/complex.md`)

Two extensions of the 1-only grammar, both stated with exact `Complex.exp`/`Complex.log` (no floats):

* **Weighted inputs** (`complex_eml.py`): a node input may be a complex affine combination of variables
  and children, and the output layer is `Re (Σ b_k T_k)` with complex `b_k`, optionally under `exp` (log link).
  Each identity below is written with `eml` directly; the nesting of `eml` is the depth (1 or 2).
* **Leaves `{1, x, i, c}`** (no weights; `c` a real parameter): the tree type `TC`, with depths by `rfl`.
  `sin (ω x)` and `cos (ω x)` (`ω > 0`) are depth 9 there, against 42 and 48 with leaves `{1, x}`.
-/

open Complex
open scoped Real

noncomputable section

namespace Eml

/-! ## Weighted inputs: depth 1 -/

/-- **Damped oscillation, depth 1**: `Re (b · eml((-γ + iω) t, 1)) = e^{-γt} (Re b · cos ωt - Im b · sin ωt)`. -/
theorem damped_re (b : ℂ) (γ ω t : ℝ) :
    (b * eml ((-γ + ω * I) * t) 1).re = Real.exp (-γ * t) * (b.re * Real.cos (ω * t) - b.im * Real.sin (ω * t)) := by
  rw [eml_x_one, mul_re, exp_re, exp_im]
  have h1 : ((-(γ : ℂ) + ω * I) * t).re = -γ * t := by simp
  have h2 : ((-(γ : ℂ) + ω * I) * t).im = ω * t := by simp
  rw [h1, h2]; ring

/-- The same in amplitude-phase form: `‖b‖ e^{-γt} cos(ωt + arg b)`. -/
theorem damped_phase (b : ℂ) (γ ω t : ℝ) :
    (b * eml ((-γ + ω * I) * t) 1).re = ‖b‖ * Real.exp (-γ * t) * Real.cos (ω * t + arg b) := by
  rw [damped_re, Real.cos_add, ← norm_mul_cos_arg b, ← norm_mul_sin_arg b]; ring

/-- **cos and sin, depth 1**: `eml(iωx, 1)` has real part `cos ωx` and imaginary part `sin ωx`
(the imaginary part is `Re (-i · T)`, a complex output coefficient). -/
theorem cos_depth1 (ω x : ℝ) : (eml (ω * x * I) 1).re = Real.cos (ω * x) := by
  rw [eml_x_one, ← ofReal_mul, exp_ofReal_mul_I_re]

theorem sin_depth1 (ω x : ℝ) : (-I * eml (ω * x * I) 1).re = Real.sin (ω * x) := by
  rw [eml_x_one, show (-I * exp (ω * x * I)).re = (exp (((ω * x : ℝ) : ℂ) * I)).im by push_cast; simp]
  exact exp_ofReal_mul_I_im _

/-- **Euclidean norm, depth 1**: `Re eml(1, x + iy) = e - ln √(x² + y²)`. -/
theorem norm_re (x y : ℝ) : (eml 1 (x + y * I)).re = Real.exp 1 - Real.log (√(x ^ 2 + y ^ 2)) := by
  rw [eml_def, sub_re, log_re, norm_add_mul_I, ← ofReal_one, ← ofReal_exp, ofReal_re]

/-- Under the log link with coefficient `-1`: `√(x² + y²)` (for `(x, y) ≠ 0`). -/
theorem norm_loglink (x y : ℝ) (h : 0 < x ^ 2 + y ^ 2) :
    Real.exp (-((eml 1 (x + y * I)).re - Real.exp 1)) = √(x ^ 2 + y ^ 2) := by
  rw [norm_re, show -(Real.exp 1 - Real.log √(x ^ 2 + y ^ 2) - Real.exp 1) = Real.log √(x ^ 2 + y ^ 2) by ring,
    Real.exp_log (Real.sqrt_pos.mpr h)]

/-- With coefficient `-2`: `x² + y²`. -/
theorem sumSq_loglink (x y : ℝ) (h : 0 < x ^ 2 + y ^ 2) :
    Real.exp (-2 * ((eml 1 (x + y * I)).re - Real.exp 1)) = x ^ 2 + y ^ 2 := by
  rw [norm_re, show -2 * (Real.exp 1 - Real.log √(x ^ 2 + y ^ 2) - Real.exp 1) =
      Real.log √(x ^ 2 + y ^ 2) + Real.log √(x ^ 2 + y ^ 2) by ring,
    Real.exp_add, Real.exp_log (Real.sqrt_pos.mpr h), Real.mul_self_sqrt h.le]

/-- **atan2, depth 1**: for `x > 0`, `Im eml(1, x + iy) = -arctan (y / x)`. -/
theorem atan2_im (x y : ℝ) (hx : 0 < x) : (eml 1 (x + y * I)).im = -Real.arctan (y / x) := by
  have hre : (x + y * I : ℂ).re = x := by simp
  have him : (x + y * I : ℂ).im = y := by simp
  have hb : |arg (x + y * I)| < π / 2 := abs_arg_lt_pi_div_two_iff.mpr (Or.inl (by rw [hre]; exact hx))
  rw [eml_def, sub_im, log_im, ← ofReal_one, ← ofReal_exp, ofReal_im, zero_sub,
    show y / x = (x + y * I : ℂ).im / (x + y * I : ℂ).re by rw [hre, him], ← tan_arg,
    Real.arctan_tan (abs_lt.mp hb).1 (abs_lt.mp hb).2]

/-! ## Weighted inputs: depth 2 -/

/-- **Power law, depth 2**: `eml(c · eml(1, x) + d, 1) = e^{c e + d} · x^{-c}` for `x > 0`. -/
theorem pow_depth2 (c d x : ℝ) (hx : 0 < x) :
    eml (c * eml 1 x + d) 1 = ((Real.exp (c * Real.exp 1 + d) * x ^ (-c) : ℝ) : ℂ) := by
  rw [eml_x_one, eml_def, ← ofReal_log hx.le, show (exp 1 : ℂ) = ((Real.exp 1 : ℝ) : ℂ) by rw [ofReal_exp]; simp,
    ← ofReal_sub, ← ofReal_mul, ← ofReal_add, ← ofReal_exp, Real.rpow_def_of_pos hx, ← Real.exp_add]
  congr 2; ring

/-- **Gaussian, depth 2 under the log link**, for every real `x ≠ 0` (negative `x` too: the branch
`log x = ln|x| + iπ` cancels in `exp (2 log x)`). With `c = -2`, `d = 2e`: `exp(-½ · Re T) = e^{-x²/2}`. -/
theorem gauss_depth2 (x : ℝ) (hx : x ≠ 0) :
    Real.exp (-(1 / 2) * (eml (-2 * eml 1 x + 2 * E) 1).re) = Real.exp (-x ^ 2 / 2) := by
  have h : eml (-2 * eml 1 x + 2 * E) 1 = (x : ℂ) ^ 2 := by
    rw [eml_x_one, eml_def, show -2 * (exp 1 - log x) + 2 * E = 2 * log x by simp only [E]; ring,
      show (2 : ℂ) * log x = log x + log x by ring, exp_add, exp_log (by exact_mod_cast hx), sq]
  rw [h, ← ofReal_pow, ofReal_re]; congr 1; ring

/-- **Relativistic factor, width 2, depth 1 under the log link**:
`exp(½ (Re eml(1, 1-v) + Re eml(1, 1+v) - 2e)) = 1/√(1 - v²)` for `|v| < 1`. -/
theorem lorentz_loglink (v : ℝ) (h1 : -1 < v) (h2 : v < 1) :
    Real.exp ((1 / 2) * ((eml 1 ((1 - v : ℝ) : ℂ)).re + (eml 1 ((1 + v : ℝ) : ℂ)).re - 2 * Real.exp 1)) =
      1 / √(1 - v ^ 2) := by
  have hm : 0 < 1 - v := by linarith
  have hp : 0 < 1 + v := by linarith
  have hre : ∀ z : ℝ, 0 < z → (eml 1 (z : ℂ)).re = Real.exp 1 - Real.log z := fun z hz => by
    rw [eml_def, sub_re, ← ofReal_log hz.le, ← ofReal_one, ← ofReal_exp, ofReal_re, ofReal_re]
  have hq : 0 < 1 - v ^ 2 := by nlinarith
  rw [hre _ hm, hre _ hp, show (1 / 2) * (Real.exp 1 - Real.log (1 - v) + (Real.exp 1 - Real.log (1 + v)) - 2 * Real.exp 1)
      = -((1 / 2) * Real.log ((1 - v) * (1 + v))) by rw [Real.log_mul hm.ne' hp.ne']; ring,
    Real.exp_neg, show (1 - v) * (1 + v) = 1 - v ^ 2 by ring, Real.sqrt_eq_rpow, Real.rpow_def_of_pos hq, one_div]
  ring_nf

/-! ## Leaves `{1, x, i, c}` without weights -/

/-- Trees with leaves `1`, `x`, `i` and real parameters `c r`. -/
inductive TC
  | one : TC
  | x : TC
  | i : TC
  | c : ℝ → TC
  | node : TC → TC → TC

namespace TC

def eval : TC → ℂ → ℂ
  | one, _ => 1
  | x, p => p
  | i, _ => I
  | c r, _ => r
  | node l r, p => eml (l.eval p) (r.eval p)

def depth : TC → ℕ
  | one => 0
  | x => 0
  | i => 0
  | c _ => 0
  | node l r => max l.depth r.depth + 1

/-- `ω x` with `ω = exp(e^r - e) > 0`, depth 4: `eml(eml(eml(r, eml(eml(1, x), 1)), 1)`. -/
def scaleT (r : ℝ) : TC := node (node (c r) (node (node one x) one)) one

/-- The multiplication tree of `Arith.mul_tree` with `x`-slot `S` and `y`-slot the leaf `i`. -/
def mulIT (S : TC) : TC :=
  node (node one (node (node (node one (node (node one (node one i)) one)) S) one)) one

/-- `e^{iωx}`, depth 9. -/
def expIωT (r : ℝ) : TC := node (mulIT (scaleT r)) one

theorem depth_expIω (r : ℝ) : (expIωT r).depth = 9 := rfl

theorem eval_scale (r x₀ : ℝ) (hx : 0 < x₀) :
    (scaleT r).eval x₀ = ((Real.exp (Real.exp r - Real.exp 1) * x₀ : ℝ) : ℂ) := by
  have h1 : eml (eml 1 (x₀ : ℂ)) 1 = ((Real.exp (Real.exp 1) / x₀ : ℝ) : ℂ) := by
    rw [ee_div _ (by exact_mod_cast hx.ne'), Tree.expE_eq]; push_cast; rfl
  have hpos : 0 < Real.exp (Real.exp 1) / x₀ := by positivity
  simp only [scaleT, eval]; rw [h1, eml_x_one, eml_def, ← ofReal_log hpos.le, ← ofReal_exp, ← ofReal_sub, ← ofReal_exp,
    Real.log_div (Real.exp_pos _).ne' hx.ne', Real.log_exp, show Real.exp r - (Real.exp 1 - Real.log x₀) =
      (Real.exp r - Real.exp 1) + Real.log x₀ by ring, Real.exp_add, Real.exp_log hx]

theorem eval_expIω (r x₀ : ℝ) (hx : 0 < x₀) :
    (expIωT r).eval x₀ = exp ((Real.exp (Real.exp r - Real.exp 1) * x₀ : ℝ) * I) := by
  have hs := eval_scale r x₀ hx
  have hne : (scaleT r).eval x₀ ≠ 0 := by rw [hs]; exact_mod_cast (by positivity : (0 : ℝ) < _).ne'
  have hI : (I : ℂ) ≠ exp E := fun h => by
    have := congrArg Complex.re h; rw [I_re, Tree.expE_eq, ofReal_re] at this
    exact (Real.exp_pos _).ne' this.symm
  simp only [expIωT, mulIT, eval]; rw [mul_tree _ _ hne I_ne_zero hI, hs, eml_x_one]

/-- **sin and cos with leaves `{1, x, i, c}`, depth 9** (`ω = exp(e^r - e)`, any `ω > 0`; `x > 0`). -/
theorem cos_leafI (r x₀ : ℝ) (hx : 0 < x₀) :
    ((expIωT r).eval x₀).re = Real.cos (Real.exp (Real.exp r - Real.exp 1) * x₀) := by
  rw [eval_expIω r x₀ hx, exp_ofReal_mul_I_re]

theorem sin_leafI (r x₀ : ℝ) (hx : 0 < x₀) :
    ((expIωT r).eval x₀).im = Real.sin (Real.exp (Real.exp r - Real.exp 1) * x₀) := by
  rw [eval_expIω r x₀ hx, exp_ofReal_mul_I_im]

end TC

end Eml
