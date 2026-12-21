# The EML graph as a generative model, and Solomonoff induction

## The process (plate notation)
```
widths    L ~ prior on depth;  m_ℓ ~ stick-breaking / IBP per layer ℓ (funnel: wide early, narrow late)
for each node n (plate over layers ℓ, nodes n ≤ m_ℓ):
    for each slot σ ∈ {left, right}:
        wiring  z_{nσj} ~ Bernoulli(π_ℓ)         over sources j (inputs and earlier nodes)  [spike]
        weight  w_{nσj} | z=1 ~ slab              (later: rational code, 2^-bits)
        const   c_{nσ}  ~ slab
roots     k ~ geometric;  b_k ~ slab;  a ~ slab
f(x)      = a + Σ_k Re(b_k · root_k(x))         (exact eml semantics, Graph.lean)
for each data point i (plate over i ≤ N):
    y_i ~ family(linkinv(f(x_i)))                  Gaussian / Poisson / NB / Bernoulli / Gamma
```
- **Prior mass.** The prior mass of a structure is 2^-bits(live subgraph). Dead nodes (unreachable from a root) are marginalised, so they cost nothing.
- **Constants.** For now a real constant costs ½·log₂ N bits (the MDL/BIC price). Later, constants become rationals with a prefix code (`notes/future_work.md` §1).

## In what sense this is Solomonoff induction
**Where it holds.**
- **Code → prior.** Encode a program (graph plus constants) with a prefix-free code of length K(G). The prior 2^-K(G) then satisfies Kraft, Σ 2^-K ≤ 1.
- **Mixture.** The posterior predictive is
  p(y* | x*, D) = Σ_G 2^-K(G) p(D | G) p(y* | x*, G) / Σ_G 2^-K(G) p(D | G).
  - This is Solomonoff's mixture with the class restricted to EML graph programs.
  - The likelihood family replaces the deterministic "output starts with the data".
- **Function-level merge.** Programs that compute the same function have their prior masses summed: P(f) = Σ_{G : ⟦G⟧ = f} 2^-K(G).
  - This is the algorithmic-probability view, so many short programs make f more probable.
  - It is exact for merges proved in Lean, such as rewrite rules and `Slot.eval_eq`. Otherwise it is numerical, by fingerprinting outputs.

**Where it does not hold.**
1. **Not universal.** The class contains no loops and no unbounded memory, so it is not Turing-complete. The dominance and convergence guarantees hold only against targets inside the class, or near it in KL.
2. **Floats.** ½·log N per float is an MDL/Laplace approximation of integrating over a continuum, not a code for a program. It depends on the data size, so the prior is not fixed in advance. Rational constants with a prefix code remove this.
3. **Truncation.** Finite depth and width caps, and approximate inference (MCMC/SVI), sample from only part of the mixture.
4. **Re-weighting layers.** Macro grammars and complex-weight tables re-weight the reference prior by design choice (`notes/complex.md`, `macro_eml.py`).

**Within the class**, the posterior concentrates on the shortest correct program, as in Solomonoff's theorem (expected cumulative KL ≤ K(true G)·ln 2). The proof carries over unchanged to a countable class with a prefix prior.

## Generating x as well (unsupervised / circuit-VAE direction; future work)
- **Model.** z ~ N(0, I_d) with small d; x = EML graph(z) + noise. The structure and its weights get the same spike-and-slab / 2^-bits prior.
  - The decoder is then a sparse symbolic circuit, and each x_j is a readable closed form in the latents.
  - With 1000 genes the graph is wide in its first layers (one root, or a shared node, per gene) and narrow at depth (few shared motifs). This is the same funnel layout as in regression.
- **Inference.** Use an amortised encoder q_φ(z | x), as in a VAE with SVI.
  - Use a discrete posterior over the graph: Gibbs/MCMC moves on the wiring z_{nσj} between SVI epochs, or a relaxed-Bernoulli guide for very wide graphs.
  - Continuous weights are inside the ELBO. The bits term is the KL to the prior on structure.
- **Solomonoff reading.** This is the mixture over generative programs for x. Its −log marginal is the description length of the data under the best short circuit.
- **Open issues.**
  - Identifiability: the latents can be rotated or warped by eml-expressible maps.
  - The ELBO landscape over discrete wiring.
  - Constants inside the decoder that the encoder must also invert.
