# The EML-SVI model as a neural network (dropout / L0 view) + novelty check (2026-12-20)

Code: `nn_parallel.py` (asserts only; runs in about 2 min on CPU). Model: `eml_svi.py`.

## 1. Derivation: our ELBO = NN loss + depth-growing L0 penalty

**Network.** A full binary tree of depth D with the same unit at every node: `eml(l, r) = exp(l) - log(r)`.
Every input slot is `g * child + (1 - g) * leaf` with `leaf = t * x + (1 - t) * 1`. Read as a NN:
the "activations" are exp (left input) and -log (right input); there are no continuous weights
inside the tree; the only weights are the affine head `y ≈ a + b Re f(x)`; and the gates g, t are
learned stochastic masks.

**Gate.** `u ~ Logistic(m_d, 1)` with `m_d = logit p_d`, `g = sigmoid(u / temp)`. Since `u = m_d + log U - log(1-U)`
this is exactly the Binary-Concrete reparameterisation (Maddison et al. 2017; Jang et al. 2017) used
by concrete dropout. One detail matters: our prior lives on u, not on g, so **temp enters only the
forward pass**. The KL term does not depend on temp, which is cleaner than putting a Concrete
density on g. `p_d = prod_{l<=d} v_l`, `v_l ~ Beta(alpha, 1)` (cumulative shrinkage).

**ELBO.** AutoNormal gives `q(u_g) = N(mu_g, s_g^2)` per gate, and Normals on logit v, a, b, log sigma. Then

    -ELBO = E_q[ NLL_StudentT(y | a + b Re f_{sigmoid(u/temp)}(x), sigma) + NLL(0 | b Im f, sigma) ]   (data term)
          + sum_gates E_{q(v)} KL( N(mu_g, s_g^2) || Logistic(m_d(v), 1) )                         (gate penalty)
          + KL(q(v) || Beta(alpha,1)) + KL(q(a,b) || N(0,10^2)) + KL(q(sigma) || HalfNormal(1))     (head / stick)

The KL on the head, `KL(q(a,b)||N(0,100))`, is L2 weight decay with coefficient 1/200 (plus
entropy). The gate KL has a 1-D closed form up to one Gaussian expectation, because
`-log Logistic(u; m, 1) = softplus(u - m) + softplus(m - u)`:

    KL_g = -1/2 log(2 pi e s^2) + E_{u~N(mu,s^2)}[ softplus(u - m) + softplus(m - u) ]
         ≈ -log s + const + |mu - m| + 2 log(1 + e^{-|mu - m|})          (s small)

`nn_parallel.py` evaluates this by 64-point Gauss–Hermite quadrature and asserts that it equals the
MC estimate (5.741 vs 5.764 ± 0.045).

**L0 reading.** Let temp → 0. The hard gate is ON iff u > 0, so `P_q(ON) = Phi(mu/s)` is a learned
keep-probability. The **exact** KL of the discrete gate, Bernoulli(q) vs Bernoulli(p_d), is

    KL = q log(q/p) + (1-q) log((1-q)/(1-p)) = lambda_d * q - H(q) - log(1 - p_d),
    lambda_d = log((1 - p_d) / p_d) = -logit p_d .

This is exactly the expected-L0 penalty of Louizos et al. (2018), `lambda * P(gate != 0)`, with a
per-gate strength lambda_d plus an entropy bonus. Under the prior mean `E p_d = (alpha/(alpha+1))^(d+1)`
with alpha = 1, the strengths are lambda_d = 0, 1.10, 1.95, 2.71, 3.43, 4.14 nats for d = 0..5
(printed and asserted to be monotone by the script). Asymptotically they grow linearly, about
(d+1) log((alpha+1)/alpha). **So the model is a dropout network over a binary tree of exp/log
units. Its keep-probabilities are learned per slot, and its L0 price for keeping a slot grows
with depth.** The t gates have m = 0: an entropy term only, no sparsity pressure.

The continuous u-space KL that SVI actually optimises is **not** a pure L0. Beyond the threshold
it keeps growing like |mu - m|, an L1 on the gate logit. Measured at m = -2, s = 0.3, relative to
mu = m: 0.85 at mu = 0, 2.63 at mu = 2, 4.60 at mu = 4, 8.59 at mu = 8. The L0 price would be
lambda = 2.0. The −log s term stops the noise from collapsing, just as the entropy term does in
concrete dropout.

**Numerical identity (nn_parallel.py).** Write the same network once as `eml_svi.model` + AutoNormal
(NumPyro) and once as a plain JAX function `plain_loss` = StudentT NLL + gate penalty + weight
decay + sigma/stick prior terms (with log-Jacobians). Use parameters after 300 SVI steps (D=3,
ln x data). Results:

- (a) For the same noise draw, `Trace_ELBO().loss` equals `plain_loss` to 1e-6 relative, on 3 draws
  (902.744088 = 902.744088, ...).
- (b) The MC mean over 4000 draws, 1517 ± 60, agrees with `Trace_ELBO(num_particles=4000)` = 1532
  within 5√2 SE. The variance is large because of draws that make sigma explode.
- (c) The MC gate penalty equals the quadrature closed form.

So "Bayesian EML regression" and "train this dropout-gated exp/log network with an L0-type
penalty" are **literally the same objective**, not an analogy.

**NN → symbolic demo (same script).** Train an MLP (1-32-32-1, tanh) on noisy data. Evaluate it
on a 200-point grid. Run the repo's exact enumerator/BIC scorer (`baselines.enumerate_posterior`)
on the MLP's predictions.

| teacher | D=3 MAP | D=4 MAP | best a+b·tree vs the TRUE f (max rel err) |
|---|---|---|---|
| MLP(ln x) | e − log x (p=0.80), **exact** | a wrong tree (p=0.28) | 5e-16 (D3), 1.3e-3 (D4) |
| MLP(x²) | e − log(e^{e^x} − x) (p=0.51) | p=1.00 approximant | 3.2e-2 (D3), 1.4e-2 (D4) |

- Distillation works at D=3. At D=4 the MLP's *systematic* error is not iid noise, and BIC over
  2M trees fits that error. Fixes: a teacher with calibrated predictive variance (MC dropout /
  ensemble), or scoring against the raw data and using the NN only as a proposal.
- x² has no tree at depth ≤ 4 (the shortest is 17 tokens, deeper than 4), so at D ≤ 4 we only get
  1–3% approximants.

## 2. Mapping table

| our component | NN analogue | paper |
|---|---|---|
| slot gate g = sigmoid(u/temp), u ~ Logistic(logit p_d, 1) | concrete-dropout mask / hard-concrete gate (Binary Concrete) | Gal, Hron, Kendall 1705.07832; Maddison 1611.00712; Jang 1611.01144; Louizos 1712.01312* |
| q(u) = N(mu, s), P(ON) = Phi(mu/s) | learned per-unit dropout (keep) rate | Gal et al. 1705.07832 |
| KL(q(u) ‖ Logistic) | expected-L0 penalty lambda_d·P(ON) − entropy (exact in the discrete limit) | Louizos 1712.01312* |
| stick-breaking p_d = prod v_l | depth-dependent drop rates; nested dropout; drop-path of whole subtrees; CUSP | Rippel 1402.0915*; Larsson (FractalNet) 1605.07648*; Legramanti 2020 |
| sampling hard trees from q at test time | MC dropout = Bernoulli VI, Bayesian model averaging over subnetworks | Gal & Ghahramani 1506.02142 |
| a, b ~ N(0, 10) | L2 weight decay 1/200 on the output layer | standard |
| continuous-weight sparsity | (none in our tree) variational / sparse VD: multiplicative Gaussian noise on weights, log-uniform prior, prune at log α > 3 | Kingma 1506.02557; Molchanov 1701.05369 |
| exp / log units, fixed op | EQL layer with one binary unit type; DARTS-style supernet over trees | Martius 1610.02995; Sahoo 1806.07259; DARTS 1806.09055* |
| temperature annealing 1 → 0.02 | Concrete / Gumbel annealing; EML v16 hardening | Jang 1611.01144; Odrzywołek 2603.21852 |
| StudentT likelihood | robust (Cauchy/Huber-like) loss | — |
| snap → many hard trees → exact evidence | KAN `auto_symbolic`; EQL threshold-and-retrain; VaSST sample-and-rank | Liu 2404.19756, 2408.10205; Sahoo 1806.07259; VaSST 2602.23561 |
| MLP → EML trees via exact scorer | symbolic distillation | Cranmer 2006.11287; SymTorch 2602.21307 |

\* ID from memory; not found in the alphaXiv index lookup. The other IDs were confirmed with lookup_paper/discover.

## 3. Symbolic networks and extraction: where we are the same and where we differ

- **EQL** (Martius & Lampert 1610.02995; EQL÷ Sahoo et al. 1806.07259): layers of fixed ops with
  dense linear maps, L1 in phase 2 then thresholding of |w| < 0.01 and retraining. Kim et al.
  (IEEE TNNLS 2020) replace L1 with L0 / hard-concrete gates. That is our gate penalty up to the
  depth schedule. Difference: EQL gates **weights** (w·0); ours select **subtree vs leaf**.
- **KAN** (Liu et al. 2404.19756; KAN 2.0 2408.10205): learnable splines on edges. After L1 +
  entropy sparsification, pruning, then **per-edge** greedy snapping: fit c·f(a x + b) + d for
  library f by R², then retrain. Related 2025–26 work: Softly Symbolifying KANs 2512.07875,
  Symbolic-KAN 2603.23854 (discrete symbolic structure), SINDy-KANs 2603.18548.
  - **Bayesian KANs:** Bayesian ReLU-KAN 2410.01687, SVGP-KAN 2512.00260 / 2512.05306, Bayesian
    KAN for RANS closures 2611.07582. All put uncertainty on *spline coefficients* (UQ); none put
    a posterior over the *symbolic structure*.
- **Distillation:** Cranmer et al. 2006.11287 (GNN messages → PySR), SymTorch 2602.21307 (a generic
  toolkit), planetary instability 2610.35617, LLMs reading NN weights 2612.24624.
- **DSR / uDSR / DVISR:** DSR (Petersen et al., ICLR 2021) is an RNN policy with risk-seeking PG.
  uDSR (Landajuela et al., NeurIPS 2022) unifies it with GP/AIF/linear models. DVISR 2605.01067
  replaces the DSR reward with the ELBO integrand: a variational posterior over expressions.
  This is the nearest "Bayesian neural SR", but the network is a sequence generator, not the
  formula.
- **Same as KAN/EQL:** relax → sparsify with a gate penalty → discretise → refit the head.
- **Different:**
  1. We snap **globally**: we sample whole trees from q (hundreds per guide) instead of rounding
     each edge greedily.
  2. Each discrete tree gets an **exact** score: a, b by closed-form LS, sigma profiled, BIC, plus
     an explicit tree prior. KAN/EQL use R² per edge and then a retrain.
  3. There are no inner continuous weights to retrain, so nothing re-adapts after the snap. This
     is good (no retrain drift) and bad (constants must be built from 1 via deep trees).
  4. The output is a weighted list of formulas (a posterior), not one formula.

## 4. Where the analogy breaks (be critical)

1. **Gate semantics.** Dropout multiplies a unit by 0/1. Our gate *switches* a slot between a
   whole subtree and a leaf (x or 1). "Off" is not zero: `exp(1) = e` and `log 1 = 0`, so turning
   off a left vs a right slot has different effects. The nearest NN analogue is FractalNet
   drop-path (dropping a whole sub-path), not unit dropout.
2. **Nested gates.** A gate matters only if all its ancestors are ON. The mean-field ELBO still
   charges lambda_d for *dead* gates. The exact scorer (canonical keys) charges only live bits,
   and with a different prior: `eml_svi.posterior` uses 2^-bits on live gates, while
   `baselines.enumerate_posterior` integrates the stick prior exactly. So the SVI objective and
   the final ranking use different priors.
3. **Snapping gap.** At temp > 0 the network computes exp/log of *blends*, which is not any tree.
   The relaxed ELBO is the ELBO of a different continuous model, and it changes as temp anneals.
   As temp → 0, sigmoid(u/temp) saturates and gradients vanish. That is why concrete dropout fixes
   temp ≈ 0.1. Gupta & LaGrow 2604.23256 show 77% of EML runs reach low soft loss but only 32%
   survive the snap. Our fix is sampling plus exact scoring. The README's own finding stands: at
   D ≤ 4 the relaxation adds nothing over prior sampling + exact scoring.
4. **L0 vs L1.** The u-space KL over-charges confident gates (linear in |mu − m|). The pure-L0
   identity holds only for the discrete KL.
5. **Activations.** exp/log are unbounded and complex-valued. The StudentT likelihood and clipping
   at 300 are stabilisers with no dropout counterpart. MC-dropout uncertainty theory (Gal 2016)
   assumes well-behaved activations.
6. **Variational dropout (Kingma/Molchanov) maps poorly.** It sparsifies *continuous weights* with
   multiplicative Gaussian noise and an improper log-uniform prior. We have no inner weights,
   only the head.
7. **Distillation** inherits the teacher's bias (D=4 ln x picks the wrong tree). The NN is a
   denoiser or proposal, not ground truth.

## 5. Novelty check (searches run 2026-12-20)

**alphaXiv `discover_papers` queries:**
- [EML, exp-minus-log, Bayesian] "Bayesian or variational inference over EML operator trees for SR"
- [single operator, Sheffer, symbolic regression, posterior] "posterior over expressions from a single universal binary operator, MCMC or variational"
- [EML, ODE, differential equations] "EML operator trees for discovering ODEs / dynamical systems"
- [EML network, wide] "wide EML networks / sums of many EML trees"
- [Bayesian KAN, Bayesian EQL] and [symbolic distillation, neural network] (for Sec. 3)

**WebSearch queries:**
- `"exp-minus-log" OR "EML operator" Bayesian OR variational OR MCMC symbolic regression`
- `EML operator exp(x)-ln(y) differential equation discovery ODE`
- `EML network wide layers "eml" nodes neural network exp minus log 2026`
- (extended) `EML trees posterior "relaxed Bernoulli" OR "hard concrete" OR "Gumbel" OR "spike-and-slab" exp minus log symbolic regression`

| hit | date | closeness |
|---|---|---|
| Erez, "Non-Monotone Response Modules and Cascades from the EML Operator for Reduced Models of Biological Dynamics" 2605.02972 | 2026-05-03 | **Closest for "EML for ODEs"; it was missing from literature.md §4a.** Uses EML as a grammar for reduced nonlinear ODEs (PKA-R, Rho-GTPase, a 50-state toy). Exhaustive enumeration of EML expressions under depth/node limits, NLS fit, ranked by held-out weighted MSE (AIC/BIC computed as diagnostics only). Not Bayesian, no posterior, no gates, univariate response modules. |
| Ipek, "Hardware-Efficient Neuro-Symbolic Networks with the EML Operator" 2604.13871 | 2026-04-15 (withdrawn v2) | DNN trunk + EML head, Gumbel-softmax leaf selection, depth 2–4. A point estimate, not Bayesian. The nearest "EML as NN layer". |
| Asanuma, EML-CD 2606.05942 | 2026-06-04 | Sigmoid-gated EML trees, temp annealing, several variables (additive). Bayesian extension listed as future work. |
| Germany-Abdo-Bakarji 2606.23179 | 2026-06-22 | Universality; parametric atoms; no Bayes, no width layer. |
| Odrzywołek 2609.11210 | 2026-09-10 | Proposes Möbius-layer nets with eml(x,1/x) activation; says matching NNs is "beyond reach". Not Bayesian. |
| Günlü, EML-AirComp 2607.16360 | 2026-07-17 | "Layered" EML trees for over-the-air computation; error propagation only. Not regression. |
| EMLUT 2612.04439 | 2026-12-02 | Hardware nonlinear-function accelerator. Irrelevant. |
| anonymous engrXiv draft (EML + MCTS + basin hopping, signal decomposition) | 2026 | Mentions MAP/L0 priors only as background. engrxiv.org is blocked from this sandbox, so not read. |
| OxiEML (Rust crate) README | 2026 | Claims SINDy-style `discover_ode` with EML. Software, unreviewed, no posterior. |
| DVISR 2605.01067; VaSST 2602.23561; BSR-SMC 2512.10849; UQ-in-SR survey 2606.06567 | 2025–26 | Bayesian/variational SR with standard operator sets, **not EML**. VaSST is the methodological template (Binary-Concrete gates + depth-decaying expansion prior + sample-and-rank). |

**Verdict.** We found no paper or preprint that combines EML (or any single-operator / Sheffer
basis) with Bayesian inference, VI, MCMC or a posterior over expressions. We also found no wide
(sum-of-trees) gated EML network. EML-for-ODEs *does* exist in one non-Bayesian form (Erez
2605.02972, enumeration + held-out MSE), so "EML for ODE discovery" alone is not new; "Bayesian /
posterior EML for ODEs" still is. The NN reading in Secs. 1–2 is standard (concrete dropout / L0
over a DARTS-like supernet, as in VaSST and Kim 2020). The new part is the operator and the exact
discrete scoring, not the VI machinery.
