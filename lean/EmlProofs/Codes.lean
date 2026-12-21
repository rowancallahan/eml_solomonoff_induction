import Mathlib

/-!
# A prefix code for EML programs: Kraft's inequality

Pure code-length definitions over `ℕ`, `ℤ`, `ℚ` (no floats) and a proof that the lengths of the
whole program code (tree structure + leaves + constants) satisfy Kraft: `∑ 2^-len ≤ 1`.
So `2^-len` is a (semi)measure on EML programs: the prior of Solomonoff induction restricted to
EML programs.  `codes.py` implements the same lengths as explicit prefix-free bit strings.

* `lenNat n = 2⌊log₂(n+1)⌋ + 1`            Elias-gamma code of `n + 1`
* `lenInt e = lenNat (zigzag e)`
* `lenRat (p/q) = 1 + lenNat |p| + lenNat (q-1)`      sign, numerator, denominator
* `lenDy ⟨k, m, s, e⟩ = lenNat k + k + 1 + lenInt e`  the float `± (1 + m/2^k) 2^e`, `m < 2^k`
* `lenConst`: tag `0` rational, `10` dyadic float, `11` the named constant `π`
* `Prog.len`: 1 bit leaf/node, then the leaf code or the two children
-/

open scoped ENNReal
open Function

namespace Eml.Codes

variable {α β : Type*}

/-- Kraft's inequality for a length function: `∑ 2^-len ≤ 1`. -/
def Kraft (len : α → ℕ) : Prop := ∑' a, (2⁻¹ : ℝ≥0∞) ^ len a ≤ 1

/-! ## Combinators -/

theorem Kraft.comp {len : α → ℕ} (h : Kraft len) {f : β → α} (hf : Injective f) :
    Kraft (len ∘ f) :=
  (tsum_comp_le_tsum_of_injective hf _).trans h

/-- First code `a`, then code `b` with a code that may depend on `a`. -/
theorem Kraft.sigma {β : α → Type*} {l : α → ℕ} {m : ∀ a, β a → ℕ} (hl : Kraft l)
    (hm : ∀ a, Kraft (m a)) : Kraft (fun x : Σ a, β a => l x.1 + m x.1 x.2) := by
  rw [Kraft, tsum_sigma']
  simp only [pow_add, ENNReal.tsum_mul_left]
  exact (tsum_le_tsum fun a => mul_le_of_le_one_right' (hm a)).trans hl

theorem Kraft.prod {l : α → ℕ} {m : β → ℕ} (hl : Kraft l) (hm : Kraft m) :
    Kraft (fun x : α × β => l x.1 + m x.2) :=
  (hl.sigma fun _ => hm).comp (f := fun x : α × β => ⟨x.1, x.2⟩) fun _ _ h => by
    simpa [Prod.ext_iff] using h

/-- A one-bit tag choosing between two codes. -/
theorem Kraft.sum {l : α → ℕ} {m : β → ℕ} (hl : Kraft l) (hm : Kraft m) :
    Kraft (Sum.elim (fun a => 1 + l a) (fun b => 1 + m b)) := by
  unfold Kraft at *
  rw [CompleteLattice.summable.tsum_sum CompleteLattice.summable]
  simp only [Sum.elim_inl, Sum.elim_inr, pow_add, pow_one, ENNReal.tsum_mul_left]
  calc _ ≤ (2⁻¹ : ℝ≥0∞) * 1 + 2⁻¹ * 1 := by gcongr
    _ = 1 := by rw [mul_one, ENNReal.inv_two_add_inv_two]

/-- `n` values coded one after the other. -/
theorem Kraft.pi {l : α → ℕ} (hl : Kraft l) : ∀ n, Kraft (fun c : Fin n → α => ∑ i, l (c i))
  | 0 => by simp [Kraft]
  | n + 1 => by
    have h := (hl.prod (Kraft.pi hl n)).comp (f := fun c : Fin (n + 1) → α => (c 0, Fin.tail c))
      fun a b h => by
        have h0 : a 0 = b 0 := congrArg Prod.fst h
        have ht : Fin.tail a = Fin.tail b := congrArg Prod.snd h
        rw [← Fin.cons_self_tail a, h0, ht, Fin.cons_self_tail]
    convert h using 2 with c
    simp [Fin.sum_univ_succ, Fin.tail]

/-! ## Atoms -/

theorem kraft_unit : Kraft (fun _ : Unit => 0) := by simp [Kraft]

theorem kraft_bool : Kraft (fun _ : Bool => 1) := by
  simp [Kraft, tsum_fintype]

/-- `k` raw bits. -/
theorem kraft_fin (k : ℕ) : Kraft (fun _ : Fin (2 ^ k) => k) := by
  simp only [Kraft, tsum_fintype, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat, ← mul_pow]
  rw [ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_pow]

/-- Unary code: `n` zeros then a one. -/
theorem kraft_unary : Kraft (fun n : ℕ => n + 1) := by
  rw [Kraft, ENNReal.tsum_geometric_add_one, ENNReal.one_sub_inv_two, inv_inv,
    ENNReal.inv_mul_cancel (by norm_num) (by norm_num)]

/-! ## Naturals (Elias gamma), integers, rationals, dyadic floats -/

/-- Elias-gamma words: `L` in unary, then `L` raw bits `r`; the word of the number `2^L + r`. -/
abbrev Gamma := Σ L : ℕ, Fin (2 ^ L)

theorem kraft_gamma : Kraft (fun x : Gamma => (x.1 + 1) + x.1) :=
  Kraft.sigma (l := fun n => n + 1) (m := fun k _ => k) kraft_unary kraft_fin

/-- The gamma word of `n + 1`. -/
def encNat (n : ℕ) : Gamma :=
  ⟨Nat.log 2 (n + 1), n + 1 - 2 ^ Nat.log 2 (n + 1), by
    have := Nat.lt_pow_succ_log_self (b := 2) (by norm_num) (n + 1)
    have := Nat.pow_log_le_self 2 (x := n + 1) (by omega)
    omega⟩

theorem encNat_injective : Injective encNat :=
  LeftInverse.injective (g := fun x => 2 ^ x.1 + (x.2 : ℕ) - 1) fun n => by
    have := Nat.pow_log_le_self 2 (x := n + 1) (by omega)
    simp only [encNat]; omega

/-- Code length of a natural: Elias gamma of `n + 1`. -/
def lenNat (n : ℕ) : ℕ := 2 * Nat.log 2 (n + 1) + 1

theorem kraft_nat : Kraft lenNat := by
  have e : lenNat = (fun x : Gamma => (x.1 + 1) + x.1) ∘ encNat := funext fun n => by
    show 2 * Nat.log 2 (n + 1) + 1 = Nat.log 2 (n + 1) + 1 + Nat.log 2 (n + 1); omega
  exact e ▸ kraft_gamma.comp encNat_injective

def zigzag (e : ℤ) : ℕ := if 0 ≤ e then (2 * e).toNat else (-2 * e - 1).toNat

theorem zigzag_injective : Injective zigzag := fun a b h => by
  unfold zigzag at h; split_ifs at h <;> omega

def lenInt (e : ℤ) : ℕ := lenNat (zigzag e)

theorem kraft_int : Kraft lenInt := kraft_nat.comp zigzag_injective

/-- Code length of a rational in lowest terms: sign bit, `|p|`, `q - 1`. -/
def lenRat (r : ℚ) : ℕ := 1 + (lenNat r.num.natAbs + lenNat (r.den - 1))

theorem kraft_rat : Kraft lenRat :=
  (kraft_bool.prod (kraft_nat.prod kraft_nat)).comp
    (f := fun r : ℚ => (decide (r.num < 0), r.num.natAbs, r.den - 1)) fun a b h => by
      simp only [Prod.mk.injEq, decide_eq_decide] at h
      have := a.den_pos; have := b.den_pos
      exact Rat.ext (by omega) (by omega)

/-- Dyadic floats at precision `k`: mantissa bits `m < 2^k`, sign, exponent. -/
abbrev Dyadic := Σ k : ℕ, Fin (2 ^ k) × Bool × ℤ

/-- The rational a dyadic word denotes: `± (1 + m / 2^k) 2^e`. -/
def Dyadic.val (d : Dyadic) : ℚ :=
  (if d.2.2.1 then -1 else 1) * (1 + (d.2.1 : ℚ) / 2 ^ d.1) * 2 ^ d.2.2.2

/-- Code length of a dyadic float: `k`, `k` mantissa bits, sign bit, exponent. -/
def lenDy (d : Dyadic) : ℕ := lenNat d.1 + (d.1 + (1 + lenInt d.2.2.2))

theorem kraft_dy : Kraft lenDy :=
  Kraft.sigma (β := fun k => Fin (2 ^ k) × Bool × ℤ) (l := lenNat)
    (m := fun k x => k + (1 + lenInt x.2.2)) kraft_nat fun k =>
    Kraft.prod (l := fun _ => k) (m := fun y : Bool × ℤ => 1 + lenInt y.2) (kraft_fin k)
      (Kraft.prod (l := fun _ => 1) (m := lenInt) kraft_bool kraft_int)

/-- A constant: a rational, a dyadic float, or `π`. -/
abbrev Const := ℚ ⊕ (Dyadic ⊕ Unit)

/-- Code length of a constant: tag `0` rational, `10` float, `11` `π`. -/
def lenConst : Const → ℕ :=
  Sum.elim (fun r => 1 + lenRat r) fun x => 1 + Sum.elim (fun d => 1 + lenDy d) (fun _ => 1 + 0) x

theorem kraft_const : Kraft lenConst := kraft_rat.sum (kraft_dy.sum kraft_unit)

/-! ## Programs -/

/-- An EML program: a binary tree of `eml` nodes over leaves `L`. -/
inductive Prog (L : Type*)
  | leaf : L → Prog L
  | node : Prog L → Prog L → Prog L

namespace Prog

variable {L : Type*} (lenL : L → ℕ)

/-- Code length of a program: one bit leaf/node, then the leaf or both children (preorder). -/
def len : Prog L → ℕ
  | leaf l => 1 + lenL l
  | node a b => 1 + (len a + len b)

def height : Prog L → ℕ
  | leaf _ => 0
  | node a b => max (height a) (height b) + 1

def unfold : L ⊕ (Prog L × Prog L) ≃ Prog L where
  toFun := Sum.elim leaf fun p => node p.1 p.2
  invFun
    | leaf l => .inl l
    | node a b => .inr (a, b)
  left_inv := by rintro (_ | ⟨_, _⟩) <;> rfl
  right_inv := by rintro (_ | _) <;> rfl

/-- Weight of a program, truncated to height `< d`. -/
noncomputable def wt (d : ℕ) (t : Prog L) : ℝ≥0∞ := if t.height < d then 2⁻¹ ^ t.len lenL else 0

/-- Kraft for the programs of height `< d`. -/
theorem kraft_lt (h : Kraft lenL) (d : ℕ) : ∑' t, wt lenL d t ≤ 1 := by
  induction d with
  | zero => simp [wt]
  | succ d ih =>
    rw [← unfold.tsum_eq, CompleteLattice.summable.tsum_sum CompleteLattice.summable]
    refine (add_le_add (?_ : _ ≤ (2⁻¹ : ℝ≥0∞)) (?_ : _ ≤ (2⁻¹ : ℝ≥0∞))).trans_eq
      ENNReal.inv_two_add_inv_two
    · calc _ = ∑' l, 2⁻¹ * (2⁻¹ : ℝ≥0∞) ^ lenL l :=
            tsum_congr fun l => by simp [wt, unfold, height, len, pow_add]
        _ ≤ 2⁻¹ * 1 := by rw [ENNReal.tsum_mul_left]; gcongr; exact h
        _ = 2⁻¹ := mul_one _
    · calc _ = ∑' p : Prog L × Prog L, 2⁻¹ * (wt lenL d p.1 * wt lenL d p.2) :=
            tsum_congr fun p => by
              by_cases h1 : p.1.height < d <;> by_cases h2 : p.2.height < d <;>
                simp [wt, unfold, height, len, h1, h2, pow_add]
        _ = 2⁻¹ * ((∑' a, wt lenL d a) * ∑' b, wt lenL d b) := by
            rw [ENNReal.tsum_mul_left, tsum_prod (f := fun a b => wt lenL d a * wt lenL d b)]
            simp only [ENNReal.tsum_mul_left, ENNReal.tsum_mul_right]
        _ ≤ 2⁻¹ * (1 * 1) := by gcongr
        _ = 2⁻¹ := by simp

/-- **Kraft for the whole program code** (tree structure + leaves), for any Kraft leaf code. -/
theorem kraft (h : Kraft lenL) : Kraft (len lenL) := by
  rw [Kraft, tsum_eq_iSup_sum]
  refine iSup_le fun s => ?_
  calc ∑ t ∈ s, (2⁻¹ : ℝ≥0∞) ^ t.len lenL
      = ∑ t ∈ s, wt lenL (s.sup height + 1) t :=
        Finset.sum_congr rfl fun t ht => by simp [wt, Nat.lt_succ_of_le (Finset.le_sup ht)]
    _ ≤ _ := sum_le_tsum s
    _ ≤ 1 := kraft_lt lenL h _

end Prog

/-- Leaves of an EML program on `p` inputs: `1`, an input `x_j`, or a coded constant. -/
abbrev Leaf (p : ℕ) := Const ⊕ (Unit ⊕ Fin (2 ^ p))

/-- Leaf code: tag `0` constant, `10` the leaf `1`, `11` then `p` bits for one of `2^p` inputs. -/
def lenLeaf (p : ℕ) : Leaf p → ℕ :=
  Sum.elim (fun c => 1 + lenConst c) fun x => 1 + Sum.elim (fun _ => 1 + 0) (fun _ => 1 + p) x

theorem kraft_leaf (p : ℕ) : Kraft (lenLeaf p) := kraft_const.sum (kraft_unit.sum (kraft_fin p))

/-- **Main theorem.** The code of EML programs with rational / float / `π` constants is Kraft:
`∑ over programs of 2^-(code length) ≤ 1`. -/
theorem kraft_eml (p : ℕ) : Kraft (Prog.len (lenLeaf p)) := Prog.kraft (lenLeaf p) (kraft_leaf p)

/-- A structure code followed by its constants (the layered-DAG case): if the structure code is
Kraft, so is structure + `n s` constants. -/
theorem kraft_structure_consts {S : Type*} {lenS : S → ℕ} (n : S → ℕ) (h : Kraft lenS) :
    Kraft (fun x : Σ s, Fin (n s) → Const => lenS x.1 + ∑ i, lenConst (x.2 i)) :=
  Kraft.sigma (β := fun s => Fin (n s) → Const) (l := lenS) (m := fun _ c => ∑ i, lenConst (c i)) h
    fun s => kraft_const.pi (n s)

end Eml.Codes
