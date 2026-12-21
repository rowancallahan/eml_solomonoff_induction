# codes: an exact prefix code for constants (replaces the 1/2 log2 N BIC term)

Files: `codes.py` (72 lines), `lean/EmlProofs/Codes.lean` (0 sorry, in `lake build`), this note.

## The code
Every finite float is a dyadic rational, so every constant has an exact finite codeword. `gamma(n)` = Elias gamma, `2 floor(log2 n) + 1` bits.

| constant | codeword | bits |
|---|---|---|
| rational p/q (lowest terms) | `0` sign gamma(\|p\|+1) gamma(q) | 2 + ... (2/3: 8, 1: 5, 0: 4) |
| float ±(1 + m/2^k) 2^e, m < 2^k | `10` gamma(k+1) [k bits of m] sign gamma(zigzag(e)+1) | 3 + k + ... |
| pi | `11` | 2 |

e and i need no name (e = eml(1,1); i is a leaf). A program = 1 bit leaf/node per tree vertex (preorder), then the leaf
(tag: constant / 1 / input index) or the two children.

A fitted constant with posterior N(value, sd²) is snapped to the codeword c minimising
`len(c) + (c - value)² / (2 sd² ln 2)` bits (prior bits + likelihood bits lost by rounding): `snap(value, sd) -> (bits, c)`.
MDL argument: a float at precision k costs ~k bits and rounds by ~|value| 2^-k; the loss term is O(1) once
|value| 2^-k ≲ sd, so k* ≈ log2(|value|/sd), and with sd = s/√N: bits ≈ **1/2 log2 N** + log2(|value|/s) + O(log log N).
BIC keeps only the first term. Measured slope of bits vs log2 N (N = 1e2..1e10, 300 constants): 0.652 (the excess over 0.5 is
gamma(k+1), the cost of stating the precision).

## Kraft (Lean, over ℕ / ℤ / ℚ, no floats)
`Kraft len := ∑' a, (1/2)^(len a) ≤ 1` (in ℝ≥0∞). Main statements:
- `kraft_eml (p) : Kraft (Prog.len (lenLeaf p))` — the whole program code: tree structure + leaves + constants, 2^p inputs.
- `kraft_const : Kraft lenConst`, with `kraft_rat` (on ℚ itself), `kraft_dy`, `kraft_nat` (gamma), `kraft_int`.
- `kraft_structure_consts`: any Kraft structure code followed by its n(s) constants is Kraft (the layered-DAG case).
- Combinators `Kraft.sigma / prod / sum / pi / comp` to build other codes.
Axioms: propext, Classical.choice, Quot.sound only. `codes.py` builds the same lengths as actual bit strings and asserts
prefix-freeness and Kraft on 20k codewords (partial sum 0.717).

## New code vs 1/2 log2 N (python codes.py)
| constant | N | 1/2 log2 N | bits (sd = \|c\|/√N) | snapped to | bits (sd = 0.1\|c\|/√N) | snapped to |
|---|---|---|---|---|---|---|
| 6.674e-11 | 200 / 1000 / 10000 | 3.8 / 5.0 / 6.6 | 17 / 24 / 26 | 5.82e-11 / 6.55e-11 / 6.73e-11 | 26 / 27 / 30 | 6.73e-11 / 6.64e-11 / 6.68e-11 |
| 0.75 | same | same | 8 / 10 / 10 | 2/3, 0.75, 0.75 | 10 / 10 / 10 | 0.75 |
| 2/3 | | | 8 / 8 / 8 | 2/3 | 8 / 8 / 8 | 2/3 |
| 4.76 | | | 8 / 8 / 12 | 5, 5, 14/3 | 16 / 16 / 16 | 4.75 |
| pi | | | 2 | pi | 2 | pi |
| 1 | | | 5 | 1 | 5 | 1 |

Verdict: except for pi (2 bits) the exact code is longer than 1/2 log2 N, by 1-6 bits for simple rationals and by ~20 bits for a
constant with a scale (G pays 13 bits for the exponent -34 alone). BIC under-charges float constants; the exact prior
penalises them more, favours snapping, and the bits no longer depend on N except through sd. Limits: rationals are searched
only up to q ≤ 64; the code is not complete (Kraft sum < 1: -0, and each value has several codewords); the code for k is
gamma, not optimal.

## For graph-v2 (do not edit graph_eml.py from here)
`from codes import snap`. For each fitted float leaf with Laplace sd: `bits, c = snap(value, sd)`; set the leaf to `c`,
re-evaluate the likelihood at `c`, and add `bits` to the prior in place of `0.5 * log2(N)`. Then the prior is exactly
2^-bits over discrete programs and no Laplace volume term remains for coded constants. Structure: each slot's choice among
n options costs log2 n bits (a probability 1/n; use ceil for a literal bit string); `kraft_structure_consts` covers it.
The collapsed a, b (g-prior) and the noise are integrated out, not coded.

## Sentence for the paper
"The prior is P(g) = 2^(-ℓ(g)), where ℓ(g) is the length of the EML program g under an explicit prefix-free binary code
(tree structure, leaves, and constants coded exactly as rationals or dyadic floats); Kraft's inequality ∑_g 2^(-ℓ(g)) ≤ 1
is machine-checked in Lean, so P is a semimeasure and the posterior is Solomonoff induction with the universal machine
replaced by the EML interpreter, i.e. Solomonoff induction restricted to EML programs."
Do not claim universality or the invariance theorem: the reference machine is not universal.
