# Is "bounded Solomonoff regression" a defensible name for graph-v2?

Short answer: not as is. Accurate today: **two-part MDL / Bayesian model selection over EML programs with a 2^-bits prior**.
"Solomonoff-style mixture over EML programs" becomes defensible after fixes 1, 3 and 6. "Solomonoff" without a qualifier does not fit, because the class is not universal (point 5).
Numbers come from `graph_eml.py` at fa6b1a6 (scratch script: Kraft sums by fixed-point iteration of the tree generating function).

1. **Kraft. Fails as coded; fixable.** Per node, the symbol code sums to exactly 1 (the LZ normalisation). Over all finite trees with free constants
   the sum is 0.554, the extinction probability of the branching process (≤ 1: holds). Two parts break it:
   (a) a rational constant on `sc` / `sh` costs extra rat_bits on top of the same 2 bits as a free constant, and the rationals sum to 0.938, so the per-node sum
   is 1.12 and the tree sum diverges. Fix: one flag bit (free or rational). (b) the exp top costs 0 or 2 bits, giving 1 + 1/4. Fix: 1 bit each, or renormalise.
   The K-prior is fine: sum_K 2^-(K+1) T^K = 1/(2 - T). DAG pointers add codewords outside the budget. Fix: a pointer flag bit per node.
   Lean: `MH`-style finite sums are easy. A statement `∑_{trees ≤ n ops} 2^-bits ≤ 1` by induction on n (T_n = leaf + u T_{n-1} + b T_{n-1}^2 ≤ q*) can be added. It does not exist yet.
2. **Constants. Holds, once stated precisely.** Coefficients a, b, sigma are collapsed exactly: Zellner g = N on b, flat a, 1/sigma (improper, common to all G).
   Free constants θ are continuous, not coded. Their evidence is LM + Laplace with a unit-information charge of 1/2 ln N each. The measure is therefore
   2^-bits(G) × [g-prior density on b] × [an implicit N(θ̂, (J'J)^-1·N) unit-information prior on θ]. That last factor is data-centred, so it is an approximation, not a density.
   Fix: write down an explicit proper prior on θ and keep Laplace as its approximation.
3. **Equivalent programs. Partly fails; the measured effect is small; fixable.** Functionally equal graphs stay separate states, each with its own 2^-bits
   (e.g. `exp(sqrt x)` and `eml(sqrt x, 1)`). So mass per *function*, summed over states, is Solomonoff-like. Two rules change the measure:
   (a) canonical sorting of add/mul arguments keeps 1 of the 2 codewords of a node with distinct arguments (factor 1/2 per such node);
   (b) a constant-free root equal, up to a + b·, to a cheaper library tree is *dropped* instead of summed.
   Tiny set (S of sampler_check, N = 30; current vs all programs kept with the commutative factor 2 restored; functions = equal fitted means):

   | data | states now / all | functions now / all | post. mass in multi-program functions, now / all | TV over functions |
   |---|---|---|---|---|
   | linear | 425 / 1675 | 336 / 351 | 0.015 / 0.993 | 0.012 |
   | exp | 738 / 2458 | 583 / 609 | 0.024 / 0.991 | 0.033 |
   | powerlaw | 741 / 2460 | 598 / 628 | 0.010 / 0.993 | 0.012 |

   Fix: restore the factor 2 per commutative node with distinct arguments, and sum (logsumexp) affine duplicates into their representative instead of dropping them.
4. **Truncation. Holds: no truncation in the target.** `bits` has no size bound. DMAX, the grammar level and the pool shape only the proposals (exact MH),
   so the prior is a sub-probability (after fix 1) over all trees. Exceptions that do act as part of the prior: the exp top exists only when most of y > 0,
   and non-states (rank-deficient designs, non-representatives of an affine class) get zero mass. sampler_check's S is a renormalised truncation, used for the test only.
5. **Universality. Fails; a restricted invariance holds.** EML + 1 (+ i) without iteration computes a fixed class of elementary functions, not every computable one, so
   there is no dominance over computable semimeasures and no universal invariance theorem. What holds: between two fixed EML encodings A and B, where B's
   macros are EML subgraphs of size ≤ s, a tree code gives bits_A ≤ s·bits_B (multiplicative). A DAG code that declares each macro once gives
   bits_A ≤ bits_B + c_dict + pointer bits (additive up to pointers). So "macros are only another reference machine" is right only for declared-once DAG codes.
6. **Prediction. Two-part MDL, not a mixture.** `bench_unified.fit1` reports the polished max-lp structure among scored ones, with plug-in mean and Laplace intervals.
   Fix (cheap): a posterior predictive averaged over chain samples, or a logsumexp-weighted average over `m.cache`. Report both.
7. **Guarantee (Barron & Cover 1991; Barron 1988; Clarke & Barron 1990).** For a Bayes mixture over a countable class with Kraft prior w, the cumulative log-loss regret
   is ≤ min_G [ln 1/w(G) + n·KL(P*‖P_G)]. With continuous parameters it gains (d_G/2) ln n + O(1). Two-part MDL (our MAP) gets Hellinger risk O(R_n), where
   R_n = min_G [bits(G) ln2 + n·KL]/n (index of resolvability).
   (a) Truth = an EML program G*: regret ≤ bits(G*) ln 2 + (d*/2) ln n + O(1), d* = K* + #free constants. Exact under the g-prior for linear-in-b cases.
   For nonlinear θ it holds asymptotically, up to the Laplace error (regular, identifiable models). This requires fix 1 (Kraft).
   (b) Truth = continuous f on a compact box: add, mul and rational constants are EML subgraphs, so polynomials with rational coefficients lie in the class, which is dense
   by Stone–Weierstrass. Hence R_n → 0 (consistency in KL / Hellinger for bounded noise). Rate example: a unit step at 0 is not uniformly approximable, but the logistic
   1/(1 + exp(-k x)) has L2 error O(k^-1/2) at a fixed node count plus 2 log2 k constant bits. So R_n ≈ [2 log2(k) ln2 + n/k]/n, minimised at k ~ n, giving O(log n / n).
   An analytic f such as Γ on [1, 2] needs polynomial degree O(log 1/ε), so O(log² 1/ε) bits by Horner.
   (c) Not given: dominance over all computable functions (point 5), any guarantee outside the box (extrapolation is a prior bet), or a guarantee for the MAP under misspecification beyond R_n.
8. **"EML + iterate-until-halt is universal". Holds in exact arithmetic, with a time bound needed; fixable as a claim.** Koiran & Moore (1999, TCS 210) simulate universal TMs by
   iterating closed-form analytic maps of R² (elementary functions incl. sin). Graça, Campagnolo & Buescu (2008, Adv. Appl. Math. 40) make the iteration robust
   (error-correcting σ(x) = x − 0.2 sin 2πx) and give polynomial-ODE versions. Complex EML yields sin, cos, polynomials and rationals, so one TM step is an EML program.
   With the principal branch, ln(exp(i z)) = i·(z wrapped to (−π, π]) for real z is an exact mod 2π. It gives frac and floor exactly, so a step on
   base-k digit encodings is exact without error correction, but it is discontinuous at integers (floats break it; the robust GCB map avoids this).
   Compiler constant c = bits of the EML step map of a fixed small UTM. Not computed; estimated at 10²–10³ nodes. An unbounded wrapper makes the prior only
   lower-semicomputable, so it cannot be sampled. A time bound (Levin Kt: bits + log2 T, or Schmidhuber's speed prior) makes it computable. The current
   prior is then the T = 1 slice of a mixture over (G, T). Citations are from memory and were not re-read here; check the exact theorem numbers before publishing.
