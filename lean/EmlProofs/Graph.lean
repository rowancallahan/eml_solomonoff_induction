import EmlProofs.ComplexWeights

/-!
# The layered EML graph class (`graph_eml.py`, `bvs_eml.py`)

* Every node is `eml(s_l, s_r)`.
* Every slot input is a sparse affine combination of the inputs `x_j` (`j ∈ S`, a `Finset` of an
  arbitrary index type `ι`, e.g. `Fin 1000` genes) and of earlier nodes, with complex weights.
* The output is `a + Σ_k Re(b_k · root_k)`, under the identity link or the log link.

We write the DAG as a tree whose slots carry affine combinations (`Slot`). A DAG with shared nodes
computes the same function at the same depth once shared nodes are copied, so this is enough
for every statement here. Depth = nesting of `eml`; affine combinations cost no depth.

Real-weight graphs have a real shadow `evalR` (with `Real.exp`, `Real.log`). `Slot.eval_eq` says the
true complex semantics equals the shadow whenever all weights are real and every right slot is
positive (`Slot.Ok`). Most proofs below, and the generated extraction certificates, go through it.
-/

open Complex
open scoped Real

noncomputable section

namespace Eml
namespace Graph

/-- A slot: `lin c S w = c + Σ_{j∈S} w_j x_j`, `plus s v l r = s + v · eml(l, r)`. -/
inductive Slot (ι : Type*) where
  | lin : ℂ → Finset ι → (ι → ℂ) → Slot ι
  | plus : Slot ι → ℂ → Slot ι → Slot ι → Slot ι

namespace Slot

variable {ι : Type*}

/-- Exact semantics, inputs real. -/
def eval : Slot ι → (ι → ℝ) → ℂ
  | lin c S w, x => c + ∑ j ∈ S, w j * (x j : ℂ)
  | plus s v l r, x => s.eval x + v * eml (l.eval x) (r.eval x)

def depth : Slot ι → ℕ
  | lin .. => 0
  | plus s _ l r => max s.depth (max l.depth r.depth + 1)

/-- Real shadow semantics. -/
def evalR : Slot ι → (ι → ℝ) → ℝ
  | lin c S w, x => c.re + ∑ j ∈ S, (w j).re * x j
  | plus s v l r, x => s.evalR x + v.re * (Real.exp (l.evalR x) - Real.log (r.evalR x))

/-- Real weights, and every `log` argument positive at `x`. -/
def Ok : Slot ι → (ι → ℝ) → Prop
  | lin c S w, _ => c.im = 0 ∧ ∀ j ∈ S, (w j).im = 0
  | plus s v l r, x => s.Ok x ∧ v.im = 0 ∧ l.Ok x ∧ r.Ok x ∧ 0 < r.evalR x

/-- The constant slot `c`. -/
def const (c : ℂ) : Slot ι := lin c ∅ 0
/-- The input slot `x_j`. -/
def var (j : ι) : Slot ι := lin 0 {j} 1
/-- A bare node `eml(l, r)` used as a slot. -/
def node (l r : Slot ι) : Slot ι := plus (const 0) 1 l r

@[simp] lemma eval_lin (c S w x) : (lin c S w : Slot ι).eval x = c + ∑ j ∈ S, w j * (x j : ℂ) := rfl
@[simp] lemma eval_plus (s v l r x) : (plus s v l r : Slot ι).eval x = s.eval x + v * eml (l.eval x) (r.eval x) := rfl
@[simp] lemma eval_const (c : ℂ) (x : ι → ℝ) : (const c : Slot ι).eval x = c := by simp [const]
@[simp] lemma eval_var (j : ι) (x) : (var j : Slot ι).eval x = x j := by simp [var]
@[simp] lemma eval_node (l r : Slot ι) (x) : (node l r).eval x = eml (l.eval x) (r.eval x) := by simp [node]
@[simp] lemma depth_const (c : ℂ) : (const c : Slot ι).depth = 0 := rfl
@[simp] lemma depth_var (j : ι) : (var j).depth = 0 := rfl
@[simp] lemma depth_node (l r : Slot ι) : (node l r).depth = max l.depth r.depth + 1 := by simp [node, depth]

lemma of_im_zero {z : ℂ} (h : z.im = 0) : z = (z.re : ℂ) := Complex.ext (by simp) (by simp [h])

/-- `eml` of two reals with a positive right argument is real. -/
lemma eml_ofReal (a b : ℝ) (hb : 0 < b) : eml a b = ((Real.exp a - Real.log b : ℝ) : ℂ) := by
  rw [eml_def, ← ofReal_log hb.le, ← ofReal_exp, ← ofReal_sub]

/-- **Real shadow theorem.** -/
theorem eval_eq (s : Slot ι) (x : ι → ℝ) (h : s.Ok x) : s.eval x = (s.evalR x : ℂ) := by
  induction s with
  | lin c S w =>
    obtain ⟨hc, hw⟩ := h
    simp only [eval, evalR]; push_cast
    rw [← of_im_zero hc]; congr 1
    exact Finset.sum_congr rfl fun j hj => by rw [← of_im_zero (hw j hj)]
  | plus s v l r ihs ihl ihr =>
    obtain ⟨hs, hv, hl, hr, hpos⟩ := h
    simp only [eval, evalR]
    rw [ihs hs, ihl hl, ihr hr, eml_ofReal _ _ hpos]; push_cast; rw [← of_im_zero hv]

end Slot

open Slot

/-- Output layer: `a + Σ_k Re(b_k · eml(l_k, r_k))`; `roots` lists `(b_k, l_k, r_k)`. -/
structure Model (ι : Type*) where
  a : ℝ
  roots : List (ℂ × Slot ι × Slot ι)

namespace Model

variable {ι : Type*}

def rootDepth (t : ℂ × Slot ι × Slot ι) : ℕ := max t.2.1.depth t.2.2.depth + 1
def depth (M : Model ι) : ℕ := (M.roots.map rootDepth).foldr max 0

/-- Linear predictor `η(x)`; the identity-link mean is `η`, the log-link mean is `exp η`. -/
def pred (M : Model ι) (x : ι → ℝ) : ℝ :=
  M.a + (M.roots.map fun t => (t.1 * eml (t.2.1.eval x) (t.2.2.eval x)).re).sum
def evalId (M : Model ι) (x : ι → ℝ) : ℝ := M.pred x
def evalLog (M : Model ι) (x : ι → ℝ) : ℝ := Real.exp (M.pred x)

def predR (M : Model ι) (x : ι → ℝ) : ℝ :=
  M.a + (M.roots.map fun t => t.1.re * (Real.exp (t.2.1.evalR x) - Real.log (t.2.2.evalR x))).sum
def Ok (M : Model ι) (x : ι → ℝ) : Prop :=
  ∀ t ∈ M.roots, t.1.im = 0 ∧ t.2.1.Ok x ∧ t.2.2.Ok x ∧ 0 < t.2.2.evalR x

theorem pred_eq (M : Model ι) (x : ι → ℝ) (h : M.Ok x) : M.pred x = M.predR x := by
  unfold pred predR; congr 1; congr 1
  refine List.map_congr_left fun t ht => ?_
  obtain ⟨hb, hl, hr, hpos⟩ := h t ht
  rw [eval_eq _ _ hl, eval_eq _ _ hr, eml_ofReal _ _ hpos]; conv_lhs => rw [of_im_zero hb]
  rw [← ofReal_mul, ofReal_re]

/-- Union of two models: intercepts add, roots concatenate. -/
def add (M N : Model ι) : Model ι := ⟨M.a + N.a, M.roots ++ N.roots⟩

theorem pred_add (M N : Model ι) (x) : (add M N).pred x = M.pred x + N.pred x := by
  simp [pred, add]; ring

theorem depth_le_iff (M : Model ι) (d : ℕ) : M.depth ≤ d ↔ ∀ t ∈ M.roots, rootDepth t ≤ d := by
  unfold depth; induction M.roots with
  | nil => simp
  | cons t l ih => simp [ih]

theorem depth_add_le (M N : Model ι) (d : ℕ) (hM : M.depth ≤ d) (hN : N.depth ≤ d) :
    (add M N).depth ≤ d := by
  rw [depth_le_iff] at *; intro t ht
  rcases List.mem_append.mp ht with h | h
  · exact hM t h
  · exact hN t h

end Model

open Model

variable {ι : Type*}

/-! ## Helper: real-weight affine slot -/

/-- `c + Σ_{j∈S} w_j x_j` with real weights. -/
def affR (c : ℝ) (S : Finset ι) (w : ι → ℝ) : Slot ι := lin c S fun j => w j

lemma evalR_affR (c : ℝ) (S : Finset ι) (w : ι → ℝ) (x) :
    (affR c S w).evalR x = c + ∑ j ∈ S, w j * x j := by simp [affR, evalR]

lemma ok_affR (c : ℝ) (S : Finset ι) (w : ι → ℝ) (x) : (affR c S w).Ok x := by
  simp [affR, Slot.Ok]

/-! ## 1. Identity-link GLM at depth 2: `η = e - (e - s)` with the root `eml(1, eml(s, 1)) = e - s` -/

def glm (c : ℝ) (S : Finset ι) (w : ι → ℝ) : Model ι :=
  ⟨Real.exp 1, [(-1, const 1, node (affR c S w) (const 1))]⟩

theorem glm_depth (c : ℝ) (S : Finset ι) (w : ι → ℝ) : (glm c S w).depth = 2 := rfl
theorem glm_roots (c : ℝ) (S : Finset ι) (w : ι → ℝ) : (glm c S w).roots.length = 1 := rfl

theorem glm_eval (c : ℝ) (S : Finset ι) (w : ι → ℝ) (x : ι → ℝ) :
    (glm c S w).evalId x = c + ∑ j ∈ S, w j * x j := by
  have hok : (glm c S w).Ok x := by
    intro t ht
    simp only [glm, List.mem_singleton] at ht; subst ht
    simp [Slot.Ok, node, const, evalR, affR, Real.exp_pos]
  rw [evalId, pred_eq _ _ hok]
  simp [predR, glm, node, const, evalR_affR, evalR]

/-- **Identity-link GLM** for any finite index set: depth 2, one root. -/
theorem glm_contained (c : ℝ) (S : Finset ι) (w : ι → ℝ) :
    ∃ M : Model ι, M.depth ≤ 2 ∧ M.roots.length = 1 ∧ ∀ x, M.evalId x = c + ∑ j ∈ S, w j * x j :=
  ⟨glm c S w, (glm_depth c S w).le, rfl, glm_eval c S w⟩

/-- 1000 genes, as asked: the theorem is uniform in `ι`; here `ι = Fin 1000`. -/
example (c : ℝ) (S : Finset (Fin 1000)) (w : Fin 1000 → ℝ) :
    ∃ M : Model (Fin 1000), M.depth ≤ 2 ∧ ∀ x, M.evalId x = c + ∑ j ∈ S, w j * x j :=
  let ⟨M, h1, _, h3⟩ := glm_contained c S w; ⟨M, h1, h3⟩

/-! ## 2. Log-link GLM mean `exp(c + Σ w x)`: depth 1 as `eml(s, 1)`; depth 2 as a log-link output -/

def expGlm (c : ℝ) (S : Finset ι) (w : ι → ℝ) : Model ι := ⟨0, [(1, affR c S w, const 1)]⟩

theorem expGlm_depth (c : ℝ) (S : Finset ι) (w : ι → ℝ) : (expGlm c S w).depth = 1 := rfl

theorem expGlm_eval (c : ℝ) (S : Finset ι) (w : ι → ℝ) (x : ι → ℝ) :
    (expGlm c S w).evalId x = Real.exp (c + ∑ j ∈ S, w j * x j) := by
  have hok : (expGlm c S w).Ok x := by
    intro t ht; simp only [expGlm, List.mem_singleton] at ht; subst ht
    simp [Slot.Ok, const, evalR, affR]
  rw [evalId, pred_eq _ _ hok]; simp [predR, expGlm, const, evalR, evalR_affR]

/-- **Log-link GLM mean** (Poisson, gamma, negative binomial) at depth 1, one root. -/
theorem expGlm_contained (c : ℝ) (S : Finset ι) (w : ι → ℝ) :
    ∃ M : Model ι, M.depth ≤ 1 ∧ M.roots.length = 1 ∧
      ∀ x, M.evalId x = Real.exp (c + ∑ j ∈ S, w j * x j) :=
  ⟨expGlm c S w, (expGlm_depth c S w).le, rfl, expGlm_eval c S w⟩

/-- The same mean as a log-link output needs the depth-2 linear predictor. -/
theorem logLink_glm_contained (c : ℝ) (S : Finset ι) (w : ι → ℝ) :
    ∃ M : Model ι, M.depth ≤ 2 ∧ ∀ x, M.evalLog x = Real.exp (c + ∑ j ∈ S, w j * x j) :=
  ⟨glm c S w, (glm_depth c S w).le, fun x => by rw [evalLog, ← evalId, glm_eval]⟩

/-! ## 3. Monomials / power laws `C · Π x_j^{a_j}` (`x_j > 0`) -/

/-- Log link, depth 1, one root `eml(1, x_j)` (`Re = e - ln x_j`) per variable. -/
def monoLog (C : ℝ) (T : Finset ι) (p : ι → ℝ) : Model ι :=
  ⟨Real.log C + Real.exp 1 * ∑ j ∈ T, p j, T.toList.map fun j => ((-p j : ℝ), const 1, var j)⟩

lemma ok_var_pos (j : ι) (x : ι → ℝ) : (var j : Slot ι).Ok x := by simp [var, Slot.Ok]

theorem monoLog_depth (C : ℝ) (T : Finset ι) (p : ι → ℝ) : (monoLog C T p).depth ≤ 1 := by
  rw [depth_le_iff]; intro t ht
  simp only [monoLog, List.mem_map] at ht; obtain ⟨j, -, rfl⟩ := ht; rfl

theorem monoLog_eval (C : ℝ) (hC : 0 < C) (T : Finset ι) (p : ι → ℝ) (x : ι → ℝ)
    (hx : ∀ j ∈ T, 0 < x j) : (monoLog C T p).evalLog x = C * ∏ j ∈ T, x j ^ p j := by
  have hok : (monoLog C T p).Ok x := by
    intro t ht; simp only [monoLog, List.mem_map, Finset.mem_toList] at ht
    obtain ⟨j, hj, rfl⟩ := ht
    simp [Slot.Ok, const, var, evalR, hx j hj]
  rw [evalLog, pred_eq _ _ hok]
  simp only [predR, monoLog, List.map_map]
  have hsum : (T.toList.map ((fun t : ℂ × Slot ι × Slot ι =>
      t.1.re * (Real.exp (t.2.1.evalR x) - Real.log (t.2.2.evalR x))) ∘
      fun j => (((-p j : ℝ) : ℂ), const 1, var j))).sum =
      ∑ j ∈ T, (-p j * (Real.exp 1 - Real.log (x j))) := by
    rw [Finset.sum_map_toList]; simp [const, var, evalR]
  have hs : Real.exp 1 * ∑ j ∈ T, p j + ∑ j ∈ T, (-p j * (Real.exp 1 - Real.log (x j))) =
      ∑ j ∈ T, p j * Real.log (x j) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun j _ => by ring
  rw [hsum, add_assoc, hs, Real.exp_add, Real.exp_log hC, Real.exp_sum]
  congr 1; refine Finset.prod_congr rfl fun j hj => ?_
  rw [Real.rpow_def_of_pos (hx j hj), mul_comm]

/-- **Power law under the log link**: depth 1, `|T|` roots. -/
theorem monomial_logLink (C : ℝ) (hC : 0 < C) (T : Finset ι) (p : ι → ℝ) :
    ∃ M : Model ι, M.depth ≤ 1 ∧ M.roots.length = T.card ∧
      ∀ x, (∀ j ∈ T, 0 < x j) → M.evalLog x = C * ∏ j ∈ T, x j ^ p j :=
  ⟨monoLog C T p, monoLog_depth C T p, by simp [monoLog], fun x hx => monoLog_eval C hC T p x hx⟩

/-- A slot `s + Σ_k b_k · eml(l_k, r_k)` built from a list of nodes. -/
def sumNodes (s : Slot ι) : List (ℂ × Slot ι × Slot ι) → Slot ι
  | [] => s
  | t :: L => plus (sumNodes s L) t.1 t.2.1 t.2.2

/-- The inner slot `e Σ p_j + Σ_j (-p_j) eml(1, x_j) = Σ_j p_j ln x_j`. -/
def logMono (T : Finset ι) (p : ι → ℝ) : Slot ι :=
  sumNodes (const ((Real.exp 1 * ∑ j ∈ T, p j : ℝ))) (T.toList.map fun j => ((-p j : ℝ), const 1, var j))

lemma logMono_aux (x : ι → ℝ) (c : ℝ) (L : List ι) (p : ι → ℝ) (hx : ∀ j ∈ L, 0 < x j) :
    (sumNodes (const (c : ℂ)) (L.map fun j => ((-p j : ℝ), const 1, var j))).Ok x ∧
    (sumNodes (const (c : ℂ)) (L.map fun j => ((-p j : ℝ), const 1, var j))).evalR x =
      c + (L.map fun j => -p j * (Real.exp 1 - Real.log (x j))).sum := by
  induction L with
  | nil => simp [sumNodes, const, Slot.Ok, evalR]
  | cons j L ih =>
    obtain ⟨h1, h2⟩ := ih fun i hi => hx i (List.mem_cons_of_mem _ hi)
    simp only [List.map_cons, sumNodes, Slot.Ok, evalR, h2, List.sum_cons]
    refine ⟨⟨h1, by simp, by simp [const, Slot.Ok], by simp [var, Slot.Ok], ?_⟩, ?_⟩
    · simp [var, evalR, hx j List.mem_cons_self]
    · simp [const, var, evalR]; ring

lemma logMono_spec (T : Finset ι) (p : ι → ℝ) (x : ι → ℝ) (hx : ∀ j ∈ T, 0 < x j) :
    (logMono T p).Ok x ∧ (logMono T p).evalR x = ∑ j ∈ T, p j * Real.log (x j) := by
  obtain ⟨h1, h2⟩ := logMono_aux x (Real.exp 1 * ∑ j ∈ T, p j) T.toList p (fun j hj => hx j (by simpa using hj))
  refine ⟨h1, ?_⟩
  rw [logMono, h2, Finset.sum_map_toList, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

lemma logMono_depth (T : Finset ι) (p : ι → ℝ) : (logMono T p).depth ≤ 1 := by
  unfold logMono; induction T.toList with
  | nil => simp [sumNodes]
  | cons j L ih => simp only [List.map_cons, sumNodes, Slot.depth, depth_const, depth_var]; omega

/-- Identity link, depth 2, one root: `d · Π x_j^{p_j} = Re(d · eml(Σ p_j ln x_j, 1))`. -/
def mono (d : ℝ) (T : Finset ι) (p : ι → ℝ) : Model ι := ⟨0, [(d, logMono T p, const 1)]⟩

theorem mono_depth (d : ℝ) (T : Finset ι) (p : ι → ℝ) : (mono d T p).depth ≤ 2 := by
  rw [depth_le_iff]; intro t ht; simp only [mono, List.mem_singleton] at ht; subst ht
  have := logMono_depth T p; simp [rootDepth]; omega

theorem mono_eval (d : ℝ) (T : Finset ι) (p : ι → ℝ) (x : ι → ℝ) (hx : ∀ j ∈ T, 0 < x j) :
    (mono d T p).evalId x = d * ∏ j ∈ T, x j ^ p j := by
  obtain ⟨h1, h2⟩ := logMono_spec T p x hx
  have hok : (mono d T p).Ok x := by
    intro t ht; simp only [mono, List.mem_singleton] at ht; subst ht
    simp [h1, const, Slot.Ok, evalR]
  rw [evalId, pred_eq _ _ hok]
  simp only [predR, mono, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, h2]
  simp only [const, evalR, ofReal_re, Finset.sum_empty, add_zero, one_re, Real.log_one, sub_zero, zero_add,
    Pi.zero_apply, zero_re, Real.exp_sum]
  congr 1
  exact Finset.prod_congr rfl fun j hj => by rw [Real.rpow_def_of_pos (hx j hj), mul_comm]

/-- **Power law / monomial under the identity link**: depth 2, one root, any coefficient `d`. -/
theorem monomial_contained (d : ℝ) (T : Finset ι) (p : ι → ℝ) :
    ∃ M : Model ι, M.depth ≤ 2 ∧ M.roots.length = 1 ∧
      ∀ x, (∀ j ∈ T, 0 < x j) → M.evalId x = d * ∏ j ∈ T, x j ^ p j :=
  ⟨mono d T p, mono_depth d T p, rfl, mono_eval d T p⟩

/-! ## 4. A GLM plus composed features (two roots) -/

/-- **GLM + power-law feature**: `c + Σ_S w x + d Π_T x^p`, depth 2, two roots. -/
theorem glm_add_monomial (c : ℝ) (S : Finset ι) (w : ι → ℝ) (d : ℝ) (T : Finset ι) (p : ι → ℝ) :
    ∃ M : Model ι, M.depth ≤ 2 ∧ M.roots.length = 2 ∧ ∀ x, (∀ j ∈ T, 0 < x j) →
      M.evalId x = c + ∑ j ∈ S, w j * x j + d * ∏ j ∈ T, x j ^ p j :=
  ⟨add (glm c S w) (mono d T p), depth_add_le _ _ _ (glm_depth c S w).le (mono_depth d T p), rfl,
    fun x hx => by rw [evalId, pred_add, ← evalId, ← evalId, glm_eval, mono_eval d T p x hx]⟩

/-- **GLM + ratio** `c + Σ_S w x + d · x_i / x_k` (`x_i, x_k > 0`, `i ≠ k`), depth 2, two roots. -/
theorem glm_add_ratio [DecidableEq ι] (c : ℝ) (S : Finset ι) (w : ι → ℝ) (d : ℝ) (i k : ι) (hik : i ≠ k) :
    ∃ M : Model ι, M.depth ≤ 2 ∧ M.roots.length = 2 ∧ ∀ x, 0 < x i → 0 < x k →
      M.evalId x = c + ∑ j ∈ S, w j * x j + d * (x i / x k) := by
  obtain ⟨M, h1, h2, h3⟩ := glm_add_monomial c S w d {i, k} (fun j => if j = i then 1 else -1)
  refine ⟨M, h1, h2, fun x hi hk => ?_⟩
  rw [h3 x (by simp [hi, hk]), Finset.prod_pair hik]
  simp [hik.symm, Real.rpow_neg_one, div_eq_mul_inv]

/-- **GLM + exponential feature** `c + Σ_S w x + d exp(c' + Σ_T v x)`: depth 2, two roots. -/
theorem glm_add_exp (c : ℝ) (S : Finset ι) (w : ι → ℝ) (d c' : ℝ) (T : Finset ι) (v : ι → ℝ) :
    ∃ M : Model ι, M.depth ≤ 2 ∧ M.roots.length = 2 ∧ ∀ x,
      M.evalId x = c + ∑ j ∈ S, w j * x j + d * Real.exp (c' + ∑ j ∈ T, v j * x j) := by
  refine ⟨add (glm c S w) ⟨0, [(d, affR c' T v, const 1)]⟩,
    depth_add_le _ _ _ (glm_depth c S w).le (by rw [depth_le_iff]; simp [rootDepth, affR, Slot.depth]), rfl,
    fun x => ?_⟩
  have hok : (⟨0, [(d, affR c' T v, const 1)]⟩ : Model ι).Ok x := by
    intro t ht; simp only [List.mem_singleton] at ht; subst ht; simp [Slot.Ok, const, evalR, affR]
  rw [evalId, pred_add, ← evalId, glm_eval, pred_eq _ _ hok]
  simp [predR, const, evalR, evalR_affR]

/-- Special case `c + Σ w x + d e^{-x_k}`. -/
theorem glm_add_expNeg [DecidableEq ι] (c : ℝ) (S : Finset ι) (w : ι → ℝ) (d : ℝ) (k : ι) :
    ∃ M : Model ι, M.depth ≤ 2 ∧ M.roots.length = 2 ∧ ∀ x,
      M.evalId x = c + ∑ j ∈ S, w j * x j + d * Real.exp (-x k) := by
  obtain ⟨M, h1, h2, h3⟩ := glm_add_exp c S w d 0 {k} (fun _ => -1)
  exact ⟨M, h1, h2, fun x => by rw [h3]; simp⟩

/-! ## 5. Logistic regression mean `σ(c + Σ w x)` at depth 3, one root

`u = 1 + eml(-z, 1) = 1 + e^{-z}` (depth 1), `t = -e + eml(1, u) = -ln u` (depth 2),
root `eml(t, 1) = 1/u` (depth 3). -/

def logistic (c : ℝ) (S : Finset ι) (w : ι → ℝ) : Model ι :=
  ⟨0, [(1, plus (const (-Real.exp 1 : ℝ)) 1 (const 1)
      (plus (const 1) 1 (affR (-c) S fun j => -w j) (const 1)), const 1)]⟩

theorem logistic_depth (c : ℝ) (S : Finset ι) (w : ι → ℝ) : (logistic c S w).depth = 3 := rfl

theorem logistic_eval (c : ℝ) (S : Finset ι) (w : ι → ℝ) (x : ι → ℝ) :
    (logistic c S w).evalId x = 1 / (1 + Real.exp (-(c + ∑ j ∈ S, w j * x j))) := by
  have hok : (logistic c S w).Ok x := by
    intro t ht; simp only [logistic, List.mem_singleton] at ht; subst ht
    simp only [Slot.Ok, const, evalR, affR]
    simp
    exact ⟨E_im, by positivity⟩
  rw [evalId, pred_eq _ _ hok]
  simp only [predR, logistic, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  simp only [evalR, evalR_affR, const, ofReal_re, Finset.sum_empty, add_zero, one_re, one_mul,
    Real.log_one, sub_zero, zero_add]
  rw [show -Real.exp 1 + (Real.exp 1 - Real.log (1 + Real.exp (-c + ∑ j ∈ S, -w j * x j))) =
      -Real.log (1 + Real.exp (-c + ∑ j ∈ S, -w j * x j)) by ring,
    Real.exp_neg, Real.exp_log (by positivity)]
  simp [Finset.sum_neg_distrib, neg_mul]; ring_nf

theorem logistic_contained (c : ℝ) (S : Finset ι) (w : ι → ℝ) :
    ∃ M : Model ι, M.depth ≤ 3 ∧ M.roots.length = 1 ∧
      ∀ x, M.evalId x = 1 / (1 + Real.exp (-(c + ∑ j ∈ S, w j * x j))) :=
  ⟨logistic c S w, (logistic_depth c S w).le, rfl, logistic_eval c S w⟩

/-! ## 6. Earlier model classes are subsets -/

/-- Single-source trees: every slot is exactly one of `1`, `x_j`, or a child node. -/
inductive MTree (ι : Type*) where
  | one : MTree ι
  | var : ι → MTree ι
  | node : MTree ι → MTree ι → MTree ι

namespace MTree

def eval : MTree ι → (ι → ℝ) → ℂ
  | one, _ => 1
  | var j, x => x j
  | node l r, x => eml (l.eval x) (r.eval x)

def depth : MTree ι → ℕ
  | one => 0
  | var _ => 0
  | node l r => max l.depth r.depth + 1

def toSlot : MTree ι → Slot ι
  | one => const 1
  | var j => Slot.var j
  | node l r => Slot.node l.toSlot r.toSlot

theorem toSlot_eval (t : MTree ι) (x) : t.toSlot.eval x = t.eval x := by
  induction t with
  | one => simp [toSlot, eval]
  | var j => simp [toSlot, eval]
  | node l r ihl ihr => simp [toSlot, eval, ihl, ihr]

theorem toSlot_depth (t : MTree ι) : t.toSlot.depth = t.depth := by
  induction t with
  | one => rfl
  | var j => rfl
  | node l r ihl ihr => simp [toSlot, depth, ihl, ihr]

/-- The univariate tree of `Tree.lean` (`eml_svi.py`) is an `MTree Unit`. -/
def ofTree : Tree → MTree Unit
  | .one => one
  | .var => var ()
  | .node l r => node (ofTree l) (ofTree r)

theorem ofTree_eval (T : Tree) (x : ℝ) : (ofTree T).eval (fun _ => x) = T.eval x := by
  induction T with
  | one => rfl
  | var => rfl
  | node l r ihl ihr => simp [ofTree, eval, ihl, ihr]

end MTree

/-- **Sparse sum of shallow trees** `a + Σ_k b_k Re T_k(x)` (each `T_k = eml(l_k, r_k)` an `MTree`)
is a graph with `k` roots and the same depth. The **single-tree** model is the case of one root. -/
def ofTrees (a : ℝ) (L : List (ℂ × MTree ι × MTree ι)) : Model ι :=
  ⟨a, L.map fun t => (t.1, t.2.1.toSlot, t.2.2.toSlot)⟩

theorem ofTrees_eval (a : ℝ) (L : List (ℂ × MTree ι × MTree ι)) (x) :
    (ofTrees a L).evalId x = a + (L.map fun t => (t.1 * eml (t.2.1.eval x) (t.2.2.eval x)).re).sum := by
  simp only [ofTrees, evalId, pred, List.map_map, add_right_inj]
  induction L with
  | nil => rfl
  | cons t L ih => simp only [List.map_cons, List.sum_cons, ih, Function.comp_apply, MTree.toSlot_eval]

theorem ofTrees_depth (a : ℝ) (L : List (ℂ × MTree ι × MTree ι)) :
    (ofTrees a L).depth = (L.map fun t => max t.2.1.depth t.2.2.depth + 1).foldr max 0 := by
  simp only [ofTrees, Model.depth, rootDepth, List.map_map, Function.comp_def, MTree.toSlot_depth]

theorem ofTrees_roots (a : ℝ) (L : List (ℂ × MTree ι × MTree ι)) : (ofTrees a L).roots.length = L.length := by
  simp [ofTrees]

/-- **Single-tree model** `a + b · Re T(x)` of `Tree.lean`, `T = eml(l, r)`: one root, same depth. -/
theorem singleTree_contained (a b : ℝ) (l r : Tree) :
    ∃ M : Model Unit, M.roots.length = 1 ∧ M.depth = (Tree.node l r).depth ∧
      ∀ x : ℝ, M.evalId (fun _ => x) = a + b * ((Tree.node l r).eval x).re := by
  refine ⟨ofTrees a [((b : ℂ), MTree.ofTree l, MTree.ofTree r)], rfl, ?_, fun x => ?_⟩
  · rw [ofTrees_depth]
    have hd : ∀ T : Tree, (MTree.ofTree T).depth = T.depth := by
      intro T; induction T with
      | one => rfl
      | var => rfl
      | node l r ihl ihr => simp [MTree.ofTree, MTree.depth, Tree.depth, ihl, ihr]
    simp [hd, Tree.depth]
  · rw [ofTrees_eval]; simp [MTree.ofTree_eval]

end Graph
end Eml
