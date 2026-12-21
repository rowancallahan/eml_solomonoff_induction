# The EML graph class: what it contains (Lean) and certified extraction

Lean: `lean/EmlProofs/Graph.lean` (semantics and containment), `Extract.lean` (tactics),
`Extracted/*.lean` (generated certificates). `lake build`: 0 errors, 0 `sorry`, 0 warnings.
`#print axioms` on every top theorem below gives only `propext, Classical.choice, Quot.sound`.
Everything uses the exact `Complex.exp`, `Complex.log`, `Real.exp`, `Real.log`. No floats.

## Semantics
- `Slot ι`: `lin c S w` = c + Σ_{j∈S} w_j x_j, or `plus s v l r` = s + v·eml(l, r).
  - `S` is a `Finset` of any index type `ι`, e.g. `Fin 1000` genes. Weights are complex. Inputs `x : ι → ℝ`.
- `Model ι`: intercept `a : ℝ` and a list of roots `(b_k, l_k, r_k)`.
  - η(x) = a + Σ_k Re(b_k · eml(l_k, r_k)).
  - `evalId` = η, `evalLog` = exp η.
- Depth = nesting of `eml`. Affine slot combinations cost no depth.
- A DAG is written as a tree, copying shared nodes. That gives the same function and the same depth, so it is enough for these theorems.
- **Real shadow** (`Slot.eval_eq`, `Model.pred_eq`): the complex semantics equals the real formula `exp(l) − log(r)` when all weights are real and every right slot is positive at x (`Ok`). Most proofs go through it.

## Containment (all for arbitrary `ι`, `S`, weights)

| function family | depth | roots | Lean theorem |
|---|---|---|---|
| identity-link GLM c + Σ_S w_j x_j | 2 | 1 | `glm_contained` (plus a `Fin 1000` instance) |
| log-link GLM mean exp(c + Σ w x), as `eml(s,1)` | 1 | 1 | `expGlm_contained` |
| same mean as a log-link output | 2 | 1 | `logLink_glm_contained` |
| power law C·Π_T x_j^{p_j}, x_j > 0, log link | 1 | \|T\| | `monomial_logLink` |
| power law d·Π_T x_j^{p_j}, identity link | 2 | 1 | `monomial_contained` |
| GLM + power-law feature | 2 | 2 | `glm_add_monomial` |
| GLM + d·x_i/x_k | 2 | 2 | `glm_add_ratio` |
| GLM + d·exp(c' + Σ v x), and GLM + d·e^{−x_k} | 2 | 2 | `glm_add_exp`, `glm_add_expNeg` |
| logistic mean σ(c + Σ w x) | 3 | 1 | `logistic_contained` |
| sparse sum of shallow single-source trees | same as trees | k | `ofTrees_eval`, `ofTrees_depth` |
| the earlier single-tree model a + b·Re T(x) (`Tree.lean`) | same as T | 1 | `singleTree_contained` |

Notes:
- **Log-link GLM at depth 1.** The mean exp(c + Σwx) is depth 1 with an identity output (`eml(s,1)`).
  - As a log-link output, it needs the depth-2 linear predictor. A depth-1 root cannot give a linear η, because Re eml(1, s) = e − ln|s|.
- **Power laws at depth 1.** Under the log link they need only depth 1, not 2: the output layer itself is the "weighted sum of eml(1, x_j)".
- **Leaf roots.** In the tree-sum theorem every root must be a node. A bare leaf root, such as x_j, is the GLM case.

## Certified extraction (`extract_lean.py`)
**Input.** A JSON graph (schema in the script's docstring):
- nodes with sparse slot weights, roots, intercept, link and domain;
- constants written as rationals, `E`, `pi`, `I`, or floats.

**What it generates.** A Lean file with three parts:
- `G : Model (Fin p)`, the graph term;
- `theorem cert : G.evalId x = f x` (or `evalLog`), with hypotheses `0 < x j` from the domain;
- a proof made of fixed tactics:
  1. `pred_eq` with `eml_ok`;
  2. `simp` on the real shadow;
  3. `eml_close`: `ring_nf`, exp/log/rpow lemmas with `positivity` side goals, then `field_simp`.
- Complex-weight graphs use `simp` with `exp_re`, `mul_re`, …, then `ring_nf`.

**The extracted formula f.**
- It is derived with sympy from the graph, or taken from the JSON's `equation` field.
- Lean then checks it. Sympy is never trusted.

**Constants.**
- Rationals and named constants (e, π) appear exactly.
- **Floats are read as their exact decimal** (`6.674e-11` → 3337/50000000000000). The theorem is about that decimal, which differs from the IEEE double by less than 1 ulp. Floats are listed in the file header.

**Output.** Certified files go to `lean/EmlProofs/Extracted/` and are part of `lake build`. Failures go to `lean/extract_failed/` with the Lean log. The summary is in `results/extract_lean.json`.

**Run on 2026-12-21.** `results/graph_models/` did not exist yet (the graph agent had not written models), so this run used hand-made benchmark graphs in `results/graph_models_examples/`:

| model | extracted equation (Lean-checked) | result |
|---|---|---|
| gravity (G is a flagged float) | 3337·x0·x1 / (5·10^13 · x2²) | certified |
| Michaelis–Menten | (3/2)·x0 / (1/4 + x0) = 6x0/(4x0+1) | certified |
| 1000-gene linear GLM, 4 nonzero weights (one is a float, 0.3) | 1 + 2x3 − x17/2 + 3x256/10 + 5x999 | certified |
| Poisson GLM (log link) | exp(x0 − 2x1 + 1/2) | certified |
| GLM + ratio (2 roots) | 2x0 + 3x1/x2 + 1/2 | certified |
| logistic (depth 3) | e^{2x0+1}/(e^{2x0+1}+1) | certified |
| damped oscillator, complex weight −1/5 + 3i, b = 1 − 2i | e^{−x0/5}(cos 3x0 + 2 sin 3x0) | certified |
| negative control: gravity graph claimed as …/x2³ | (wrong) | **fails, as it should** |

7/7 correct claims certify, and the wrong claim is rejected.

**Limits.**
- A failure does not prove that the claim is false. It may only mean the tactics were not strong enough.
- Expected weak spots:
  - right slots that `positivity` cannot show are positive, such as a difference of terms;
  - formulas needing trig or branch identities beyond `exp_re` and `mul_re`;
  - very large graphs, where `simp` becomes slow.
- Rerun `python extract_lean.py` once `results/graph_models/` exists.
