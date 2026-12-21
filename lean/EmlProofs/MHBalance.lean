import Mathlib

/-!
# Detailed balance of graph-v2's MCMC (statement; proven parts marked)

Finite state space `α` (the tiny-graph space S of `sampler_check.py`, or any finite truncation).
Target `π x = exp (lp x)`, lp = log prior + collapsed log evidence (`graph_eml.Model.state(...).lp`).

Every graph_eml / deep_moves move is coded as: propose y from x, accept with
`min 1 (exp (lp y - lp x + lq x y))`, where the code's `lq x y` is meant to be `log q(y → x) - log q(x → y)`
(`Chain.mh(st2, lq)`; the deep moves compute the same on proposal paths).

PROVEN here (no `sorry`):
* `detailed_balance`  : the MH kernel of any nonnegative proposal (rows may sum to < 1: proposals that leave S,
                        or are not states, stay at x) is reversible w.r.t. π.
* `kernel_row_sum`, `stationary` : it is a stochastic matrix and π P = π.
* `mixture_db`        : a weighted mixture of reversible kernels is reversible (the random choice of move).
* `comp_stationary`   : a composition of π-stationary kernels is π-stationary (a sweep, then tempering swaps).
* `codeAccept_eq`     : the coded acceptance equals the MH acceptance whenever the code's `lq` is the log proposal ratio.
* `swap_accept_eq`    : the tempering swap acceptance `min 1 (exp ((b₁ - b₂) (l₂ - l₁)))` is MH for the product target.

NOT PROVEN (open obligations, one per move; checked numerically by `sampler_check.py`'s detailed-balance test):
* `LqCorrect q lq` for each of informed, block, screen, indep, edit, wrap (graph_eml) and deep, deep2, factor (deep_moves):
  the Python `lq` equals `log q(y → x) - log q(x → y)` for the proposal the code actually samples.
  This needs a Lean model of each proposal (pool tables, Barker weights, label sums of `qto`), which is not written.
* The target itself: `lp` is graph_eml's number. Laplace / LM fits make it a deterministic function of the structure
  only if the fit is started from a fixed point (the harness fixes it up front; in `graph_eml.run` the first visit decides).
-/

open Finset

namespace MH

set_option linter.unusedSectionVars false

variable {α : Type*} [Fintype α] [DecidableEq α]

/-- Metropolis–Hastings acceptance probability (division by 0 is 0 in Lean: q x y = 0 never matters). -/
noncomputable def accept (π : α → ℝ) (q : α → α → ℝ) (x y : α) : ℝ :=
  min 1 (π y * q y x / (π x * q x y))

/-- MH transition kernel: move to y ≠ x with prob q x y * accept; everything else stays at x. -/
noncomputable def kernel (π : α → ℝ) (q : α → α → ℝ) (x y : α) : ℝ :=
  if x = y then 1 - ∑ z ∈ univ.erase x, q x z * accept π q x z else q x y * accept π q x y

lemma mul_min_div {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : a * min 1 (b / a) = min a b := by
  rcases ha.eq_or_lt with h | h
  · subst h; simp [min_eq_left hb]
  · rw [mul_min_of_nonneg _ _ h.le, mul_one, mul_div_cancel₀ _ h.ne']

/-- PROVEN. Detailed balance of one MH kernel. -/
theorem detailed_balance (π : α → ℝ) (q : α → α → ℝ) (hπ : ∀ x, 0 ≤ π x) (hq : ∀ x y, 0 ≤ q x y)
    (x y : α) : π x * kernel π q x y = π y * kernel π q y x := by
  by_cases h : x = y
  · subst h; rfl
  · simp only [kernel, h, Ne.symm h, ite_false]
    rw [← mul_assoc, ← mul_assoc, accept, accept,
      mul_min_div (mul_nonneg (hπ x) (hq x y)) (mul_nonneg (hπ y) (hq y x)),
      mul_min_div (mul_nonneg (hπ y) (hq y x)) (mul_nonneg (hπ x) (hq x y)), min_comm]

/-- PROVEN. Rows of the kernel sum to 1. -/
theorem kernel_row_sum (π : α → ℝ) (q : α → α → ℝ) (x : α) : ∑ y, kernel π q x y = 1 := by
  rw [← Finset.add_sum_erase _ _ (mem_univ x)]
  have : ∑ y ∈ univ.erase x, kernel π q x y = ∑ y ∈ univ.erase x, q x y * accept π q x y :=
    sum_congr rfl (fun y hy => by simp [kernel, (ne_of_mem_erase hy).symm])
  rw [this]; simp [kernel]

/-- PROVEN. π is stationary. -/
theorem stationary (π : α → ℝ) (q : α → α → ℝ) (hπ : ∀ x, 0 ≤ π x) (hq : ∀ x y, 0 ≤ q x y) (y : α) :
    ∑ x, π x * kernel π q x y = π y := by
  calc ∑ x, π x * kernel π q x y = ∑ x, π y * kernel π q y x :=
        sum_congr rfl (fun x _ => detailed_balance π q hπ hq x y)
    _ = π y := by rw [← mul_sum, kernel_row_sum, mul_one]

/-- A random choice among kernels (graph_eml: the move is drawn with fixed weights each step). -/
noncomputable def mixture {ι : Type*} [Fintype ι] (w : ι → ℝ) (P : ι → α → α → ℝ) (x y : α) : ℝ :=
  ∑ i, w i * P i x y

/-- PROVEN. A mixture of reversible kernels is reversible. -/
theorem mixture_db {ι : Type*} [Fintype ι] (π : α → ℝ) (w : ι → ℝ) (P : ι → α → α → ℝ)
    (h : ∀ i x y, π x * P i x y = π y * P i y x) (x y : α) :
    π x * mixture w P x y = π y * mixture w P y x := by
  simp only [mixture, mul_sum]
  exact sum_congr rfl (fun i _ => by rw [mul_left_comm, h i x y, mul_left_comm])

/-- One kernel after another (a sweep of moves, then the tempering swap). -/
noncomputable def comp (P Q : α → α → ℝ) (x z : α) : ℝ := ∑ y, P x y * Q y z

/-- PROVEN. Composition keeps π stationary. -/
theorem comp_stationary (π : α → ℝ) (P Q : α → α → ℝ) (hP : ∀ y, ∑ x, π x * P x y = π y)
    (hQ : ∀ z, ∑ y, π y * Q y z = π z) (z : α) : ∑ x, π x * comp P Q x z = π z := by
  simp only [comp, mul_sum]
  rw [sum_comm]
  calc ∑ y, ∑ x, π x * (P x y * Q y z) = ∑ y, (∑ x, π x * P x y) * Q y z :=
        sum_congr rfl (fun y _ => by rw [sum_mul]; exact sum_congr rfl (fun x _ => by ring))
    _ = π z := by simp only [hP]; exact hQ z

/-- What the Python code accepts with: `log u < lp y - lp x + lq` (`Chain.mh`). -/
noncomputable def codeAccept (lp : α → ℝ) (lq : α → α → ℝ) (x y : α) : ℝ :=
  min 1 (Real.exp (lp y - lp x + lq x y))

/-- The per-move obligation: the code's lq is the log proposal ratio (NOT PROVEN for any move; tested numerically). -/
def LqCorrect (q : α → α → ℝ) (lq : α → α → ℝ) : Prop :=
  ∀ x y, 0 < q x y → 0 < q y x → lq x y = Real.log (q y x) - Real.log (q x y)

/-- PROVEN. If the obligation holds, the coded acceptance is the MH acceptance for π = exp ∘ lp. -/
theorem codeAccept_eq (lp : α → ℝ) (q lq : α → α → ℝ) (h : LqCorrect q lq) (x y : α)
    (hxy : 0 < q x y) (hyx : 0 < q y x) :
    codeAccept lp lq x y = accept (fun z => Real.exp (lp z)) q x y := by
  simp only [codeAccept, accept, h x y hxy hyx]
  congr 1
  rw [show lp y - lp x + (Real.log (q y x) - Real.log (q x y)) = (lp y + Real.log (q y x)) - (lp x + Real.log (q x y)) by ring,
    Real.exp_sub, Real.exp_add, Real.exp_add, Real.exp_log hxy, Real.exp_log hyx]

/-- PROVEN. Tempering swap of two chains at inverse temperatures b₁, b₂ (target exp (b lev + lpr) each):
the coded acceptance `min 1 (exp ((b₁ - b₂) (lev y - lev x)))` is the MH acceptance of the symmetric swap proposal
for the product target. -/
theorem swap_accept_eq (lev lpr : α → ℝ) (b₁ b₂ : ℝ) (x y : α) :
    min 1 (Real.exp ((b₁ - b₂) * (lev y - lev x))) =
      min 1 ((Real.exp (b₁ * lev y + lpr y) * Real.exp (b₂ * lev x + lpr x)) /
             (Real.exp (b₁ * lev x + lpr x) * Real.exp (b₂ * lev y + lpr y))) := by
  congr 1
  rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_sub]
  congr 1; ring

end MH
