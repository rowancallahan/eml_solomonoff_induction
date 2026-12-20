# EML identities checked in Lean 4 + Mathlib

Lean project: `lean/` (Lean `v4.37.0`, Mathlib `v4.37.0`). Build it with
`cd lean && lake exe cache get && lake build`. It builds with **0 errors, 0 `sorry`, 0 custom axioms**.
`#print axioms` on the top theorems (`eval_sin`, `family_sq`) lists only `propext`,
`Classical.choice` and `Quot.sound`, which every Mathlib proof uses.

Everything is stated for the exact functions `Complex.exp` and `Complex.log` (principal branch)
and `Real.exp` and `Real.log`. No floats are involved. `eml x y := Complex.exp x - Complex.log y`
(`EmlProofs/Basic.lean`).
Notation: `e = exp 1`. A key such as `11xE1EE` is the tree in reverse Polish notation (RPN),
the paper's format, with `E` standing for eml. Its length is the paper's complexity `K`.
"Strip" means `-π < im z ≤ π`, the region where `log (exp z) = z`. Every real number is in it.

**Lean's `log 0 = 0`:** Mathlib defines `Complex.log 0 = 0` instead of `-∞`. The paper's
shortest trees for `-x`, `1/x` and `x+y` (K = 15, 15, 19) use `ln 0 = -∞`, so they are wrong in
Lean. We searched again by enumeration under Lean's convention and give the shortest trees that
are valid there. Their exceptional points are isolated, and each one is stated as a hypothesis.

## 1. Basic identities (`EmlProofs/Basic.lean`)

| EML tree | key (K) | denotes | domain hypothesis | Lean theorem | status |
|---|---|---|---|---|---|
| eml(x,1) | `x1E` (3) | exp x | none (all of ℂ) | `Eml.eml_x_one` | proved |
| eml(1,1) | `11E` (3) | e | none | `Eml.eml_one_one` | proved |
| eml(1,eml(x,1)) | `1x1EE` (5) | e − x | x in the strip (ℂ); every real x | `Eml.e_sub`, `Eml.e_sub_real` | proved |
| eml(eml(1,x),1) | `1xE1E` (5) | e^e / x | x ≠ 0 | `Eml.ee_div` | proved |
| eml(eml(1,eml(x,1)),1) | `1x1EE1E` (7) | exp(e − x) = e^e·e^(−x) | x in the strip | `Eml.exp_e_sub`, `Eml.ee_mul_exp_neg` | proved |
| eml(1,eml(eml(1,x),1)) | `11xE1EE` (7) | ln x | arg x ≠ π (includes x = 0, where both sides are junk 0) | `Eml.ln_tree` | proved |
| same | `11xE1EE` (7) | ln x (real) | real x > 0 | `Eml.ln_tree_real` | proved |
| same | `11xE1EE` (7) | ln x − 2πi | arg x = π (negative real axis: the branch jump the paper mentions) | `Eml.ln_tree_neg_axis` | proved |
| eml(1,eml(eml(1,1),1)) | `111E1EE` (7) | 0 | none | `Eml.zero_tree` | proved |
| eml(1,eml(eml(1,eml(x,1)),1)) | `11x1EE1EE` (9) | x (identity) | −π < im x < π; every real x | `Eml.ln_exp_tree` | proved |
| eml(eml(1,eml(eml(1,z),1)),1) | `11zE1EE1E` (9) | z (exp of the ln tree) | z ≠ 0, with **no branch condition** | `Eml.exp_ln_tree` | proved |

## 2. Arithmetic (`EmlProofs/Arith.lean`, plus `Trig.lean` for constants, i, sin and cos)

| EML tree | key (K) | denotes | domain hypothesis | Lean theorem | status |
|---|---|---|---|---|---|
| eml(ln x, eml(y,1)) | `11xE1EEy1EE` (11) | x − y | x ≠ 0, y in the strip (real: x ≠ 0) | `Eml.sub_tree`, `Eml.sub_tree_real` | proved |
| eml(ln x, eml(1,1)) | `11xE1EE11EE` (11) | x − 1 | x ≠ 0 | `Eml.sub_one_tree` | proved |
| eml(ln(eml(1,eml(x,1))), eml(eml(1,1),1)) = (e−x)−e | `111x1EEE1EE11E1EE` (17) | −x | x in the strip, x ≠ e | `Eml.neg_tree`, `Eml.neg_tree_real` | proved |
| the same tree at x = e | (17) | 1 − e (≠ −e) | x = e | `Eml.neg_tree_at_e` | proved (shows the hypothesis x ≠ e is needed) |
| eml(eml(ln(eml(1,x)), eml(eml(1,1),1)), 1) | `111xEE1EE11E1EE1E` (17) | 1/x | x ≠ 0, x ≠ e^e | `Eml.inv_tree` | proved |
| eml(eml(1,eml(eml(ln(eml(1,y)),x),1)),1) | `1111yEE1EExE1EE1E` (17) | x·y | x ≠ 0, y ≠ 0, y ≠ e^e (no branch condition) | `Eml.mul_tree` | proved |
| the same tree with y := x | `1111xEE1EExE1EE1E` (17) | x² | x ≠ 0, x ≠ e^e | `Eml.sq_tree` | proved |
| eml(eml(ln(eml(1,y)), eml(eml(1,x),1)), 1) | `111yEE1EE1xE1EE1E` (17) | x / y | x ≠ 0, y ≠ 0, y ≠ e^e | `Eml.div_tree` | proved |
| eml(ln x, eml(NEG(y),1)) | `11xE1EE111y1EEE1EE11E1EE1EE` (27) | x + y | x ≠ 0, −π < im y < π, y ≠ e (real: x ≠ 0, y ≠ e) | `Eml.add_tree`, `Eml.add_tree_real` | proved |
| (e−1) − e | `11111EEE1EE11E1EE` (17) | −1 | none | `Eml.Tree.eval_minusOne` | proved |
| 1 − (−1) | (27) | 2 | none | `Eml.Tree.eval_two` | proved |
| ln-tree(−1) | (23) | −iπ (the cut sends it to −iπ rather than +iπ) | none | `Eml.Tree.eval_negPiI` | proved |
| DIV(ln-tree(−1), 2) | (65) | −iπ/2 | none | `Eml.Tree.eval_halfNegPiI` | proved |
| exp(−iπ/2) | (67) | −i | none | `Eml.Tree.eval_negI` | proved |
| NEG(−i) | (83) | **i** | none | `Eml.Tree.eval_i` | proved |
| exp(MUL(x, i)) | (101) | e^(ix) | real x ≠ 0 | `Eml.Tree.eval_expI` | proved |
| DIV(ADD(e^(ix), INV(e^(ix))), 2) | (285, depth 48) | **cos x** | real x ≠ 0, cos x ≠ 0 | `Eml.Tree.eval_cos` | proved |
| DIV(SUB(e^(ix), INV(e^(ix))), MUL(2, i)) | (367, depth 42) | **sin x** | real x ≠ 0, sin x ≠ 0 | `Eml.Tree.eval_sin` | proved |

The trees in section 2 are written as Lean definitions (`subT`, `negT`, `invT`, `mulT`, `divT`,
`addT`, `minusOneT`, `twoT`, `iT`, `cosT`, `sinT`). Lean computes their `K` with `#eval`.
The trees for i, cos and sin are certified but far from minimal. The paper's lower bound for i
is K > 55, and its compiler output is K = 131.

## 3. Tree families and regression families (`EmlProofs/Tree.lean`)

`inductive Tree | one | var | node l r` with denotation `Tree.eval : Tree → ℂ → ℂ`, and
`family D T := { x ↦ a + b·T(x) : a, b ∈ ℝ }` (functions `D → ℂ`). Each theorem is an
**equality of sets of functions**:

| tree | key (K) | family {a + b·T(x)} equals | domain D | Lean theorem | status |
|---|---|---|---|---|---|
| eml(1,eml(x,1)) | `1x1EE` (5) | {c + d·x}: linear regression | all of ℝ | `family_eSub` | proved |
| eml(1,eml(eml(1,eml(x,1)),1)) | `11x1EE1EE` (9) | {c + d·x}: linear regression | all of ℝ | `family_id9` | proved |
| eml(ln x, e) | `11xE1EE11EE` (11) | {c + d·x} | x ≠ 0 | `family_subOne` | proved |
| eml(x,1) | `x1E` (3) | {c + d·eˣ}: exponential mean | all of ℝ | `family_exp` | proved |
| eml(eml(1,eml(x,1)),1) | `1x1EE1E` (7) | {c + d·e^(−x)}: exponential decay | all of ℝ | `family_expNeg` | proved |
| eml(eml(1,x),1) | `1xE1E` (5) | {c + d/x}: inverse regression | x ≠ 0 | `family_inv` | proved |
| eml(1,eml(eml(1,x),1)) | `11xE1EE` (7) | {c + d·ln x}: log regression | x > 0 | `family_ln` | proved |
| x² tree | (17) | {c + d·x²} | x ≠ 0, x ≠ e^e | `family_sq` | proved |
| any tree with no `x` leaf | | constant function | all of ℂ | `eval_const_of_noVar` | proved |

All of these come from one general lemma, `family_eq_linFamily`: if `T(x) = α + β·g(x)` on D
with real α, β and β ≠ 0, then `family D T = {c + d·g}`.

Not attempted: a classification of the form "every depth ≤ 2 tree whose denotation is affine is
one of these shapes". It would need transcendence and independence arguments about exp and log
that Mathlib does not provide off the shelf.

## Rewrite rules (certified quotient)

`EquivOn D S T :≡ ∀ x ∈ D, S.eval x = T.eval x`. It is proved to be an equivalence relation
(`equivOn_equivalence`) and a **congruence** (`EquivOn.node_congr`). So the quotient
`QTree D := Quotient (setoidOn D)` is well defined, and `node` (`QTree.node`) and the
denotation (`QTree.eval`) both carry over to it. A prior over `QTree` therefore puts its mass on
functions rather than on syntax. Every rule below is a theorem. `posReals` = {x real, x > 0} ⊂ ℂ.

| rule | LHS key | RHS key | where it holds | Lean theorem | status |
|---|---|---|---|---|---|
| R1 exp∘ln: eml(ln T, 1) ≈ T | `11TE1EE1E` | `T` | wherever T(x) ≠ 0 | `rule_exp_ln` | proved |
| R2 ln∘exp: ln(eml(T,1)) ≈ T | `11T1EE1EE` | `T` | wherever −π < im T(x) < π (every real value) | `rule_ln_exp` | proved |
| R3a identity, depth 4 vs leaf | `11x1EE1EE` | `x` | x > 0 (in fact all real x) | `rule_id9_a` | proved |
| R3b identity, a second depth-4 tree | `11xE1EE1E` | `x` | x > 0 | `rule_id9_b` | proved |
| R4 shifted log: eml(A, eml(eml(A,T),1)) = ln T for every real-valued A | `AATE1EE` (general) | ln-tree of T | im A(x) = 0, arg T(x) ≠ π | `rule_shifted_log` | proved |
| R4 instance, A = e (depth 4 vs depth 3) | `11E11ExE1EE` (11) | `11xE1EE` (7) | x > 0 | `rule_shifted_log_e` | proved |
| R5 exp 0 = 1 | `111E1EE1E` (9) | `1` | everywhere | `rule_exp_zero` | proved |
| R6a another spelling of 0 | `111E1EE` (7) | `11E11E1E1EE` (11) | everywhere | `rule_zero_a` | proved |
| R6b another spelling of 0 | `111E1EE` (7) | `111E1EE11EE` (11) | everywhere | `rule_zero_b` | proved |
| R7 **artifact of Lean's log 0 = 0** | `1111E1EEE` (9) | `11E` (3) | holds in Lean only; under IEEE floats the LHS is +∞. **Do not use numerically.** | `rule_junk_e` | proved (flagged) |
| R8 commutativity of MUL: MUL(S,T) ≈ MUL(T,S) | `1111TEE1EESE1EE1E` | `1111SEE1EETE1EE1E` | S, T ≠ 0 and ≠ e^e at x | `rule_mul_comm` | proved |

How the rules were found: numerical collision search on positive reals with Lean's `log 0 = 0`.
- **Depth ≤ 3 (1446 trees, leaves {1, x}):** no collisions at all. Every depth ≤ 3 tree that
  stays finite computed a different function at 5 generic points. This is evidence, not a Lean
  proof.
- **Depth 4:** genuine collisions start here. Examples are R3, R4 and R6, and R7, which exists
  only because of `log 0 = 0`. Most other "collisions" the float search reported at depth 4 were
  rounding artefacts of values like e^(e^e) − ε, so they were discarded.

**Completeness is not claimed.** The rules generate *some* of the equivalence, not all of it.
Deciding whether two exp-log terms are equal (zero equivalence) is open in general. For
exp-log constants it depends on Schanuel's conjecture, and with sin or |·| it is undecidable
(Richardson). So `QTree` is certified *sound*: merged trees really are equal. It is not
certified *complete*: some distinct classes may still denote the same function.

## Open or not done
- The paper's shortest trees for −x, 1/x and x+y (K = 15, 15, 19) need `ln 0 = −∞`, so they do
  not hold in Mathlib's semantics. We give K = 17, 17, 27 trees instead, each with explicit
  isolated exclusions (x ≠ e for −x, x ≠ e^e for 1/x). A meet-in-the-middle search found no
  x + y tree of the form eml(A,B) with A and B each of size ≤ 15 that is valid under `log 0 = 0`.
  That search is heuristic (hash matching), so it is not a proof that none exists.
- The exclusions for cos and sin (x ≠ 0 and cos x ≠ 0, or sin x ≠ 0) come from the composed
  MUL and DIV trees needing a nonzero first argument. Shorter or exclusion-free trees probably
  exist; we did not search for them.
- Not attempted: classifying all affine depth ≤ 2 trees, completeness of the rewrite system,
  and Lean proofs that depth ≤ 3 trees are pairwise distinct.
