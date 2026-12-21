# Reviewer report: novelty and attack surface (2026-12-21)

Read: main notes, origin/{graph-model, graph-linear, autofe, calibration, report, single-graph-theory}. Literature checked with
alphaXiv (IDs below were looked up, not recalled). Verdict first: **the idea is publishable only as a combination, the headline
claim is not yet supported by our own numbers, and the benchmark would not survive review.**

## 1. Novelty, claim by claim
| claim | status | prior work |
|---|---|---|
| Bayesian posterior over expressions, MCMC | **known** | BSR (Jin 1910.08892), Bayesian Machine Scientist (Guimerà 2020), PySIPS SMC (2512.10849), ERRLESS / GFlowNet (2608.09617), GFN-SR |
| SVI with relaxed gates over a tree skeleton, collapsed linear head over K trees | **known** | VaSST (2602.23561) is the same template; Deep VI SR (2605.01067); EQL + L0 gates (Kim 2020) |
| 2^-bits prior = "Solomonoff" | **known, and oversold** | BMS already uses a description-length posterior; Exhaustive SR (Bartlett 2211.11461, 2507.13033) is MDL with a code length for constants; DL-guided GP (2605.22374) |
| EML as the SR grammar | **known** | Odrzywołek 2603.21852 Sec. 4.3; Gupta-LaGrow 2604.23256; EML-CD 2606.05942; Erez 2605.02972 (exhaustive EML enumeration for ODEs); OxiEML |
| Bayesian treatment of EML graphs | **new** (no hit in two search rounds; EML-CD lists it as future work) | - |
| "Universal approximator that returns the exact formula" | **not ours** | It is the last sentence of Odrzywołek's abstract. Universality is proved only for a 6-parameter generalised atom (Germany et al. 2606.23179), not pure EML, and not for a 9-node graph |
| Sum of roots under a g-prior, sparse p > n regression | **known** | Zellner / Liang et al. 2008 g-priors, beta-binomial model priors, Zanella 2020 informed proposals: our linreg sampler is textbook Bayesian variable selection |
| Interactions with heredity; products / ratios + sparse selection | **known** | Chipman 1996, hierNet, SISSO, autofeat, FFX, iBART (2110.10195), BGNLM (2507.06776) |
| Calibrated intervals on constants | **known** | Laplace / NUTS given a structure is standard; SR-UQ survey 2606.06567 |
| Lean-certified graph = equation | **new but small** | AI Descartes (2109.01634) uses a theorem prover for a stronger statement (derivability from axioms) |
| One model containing linear regression, GLMs, power laws and deep formulas, with Lean containment proofs | **new in combination** | BSR / VaSST / BMS do not show the linear and p > n regimes; variable-selection work does not return nonlinear formulas |

Genuinely new: (a) a Bayesian posterior on EML graphs, (b) Lean containment theorems plus per-model extraction certificates,
(c) the diagnosis in single_graph_posterior.md that the failures are in the score, not the search, (d) depth atlas / lower bounds.

## 2. What a skeptical reviewer attacks
1. **The single model does not work yet.** unified.md's own verdict is "No": classic 110/240 vs 211 (macro) and 125 (pure EML);
   wide 76/108 vs 92; single 7/19; deep 3/8. The only graph-v2 result is linreg, and SUMMARY.md says that is the spike-and-slab
   sampler on leaves, not the graph MCMC. The paper's central claim is an aspiration.
2. **EML is decorative where we win.** The 211/240 comes from macros (mul, sin, cos, ln(. + c)) priced by a library, with
   continuous constants; pure EML gets 125 and misses every sum inside a nonlinearity and all trig. No ablation shows EML beats
   the same sampler on {+, x, exp, ln}. In pure EML x+y costs 19 leaves, x*y 17, pi > 53, so the honest EML prior penalises
   ordinary physics; the macros undo exactly that.
3. **"Solomonoff" does not hold.** Bounded-depth, non-Turing-complete class = an MDL grammar prior. Float constants at
   1/2 log2 N bits are BIC and data-dependent; Kraft is not asserted; function-level merging is numerical. "A constant is a
   collapsed subtree" contradicts the pricing: 2 is 19 leaves and i > 55, yet they are charged as cheap leaves. And EML does not
   even give all elementary functions in the differential-algebra sense (Smith; Carney 2605.01636).
4. **Self-made benchmarks, tuned on.** 40 classic equations, positive boxes, N = 300, homoscedastic noise, beam and prune rules
   changed during development, our own recovery test (refit constants to the noiseless truth). No SRBench / SRSD / ODEBench
   number anywhere. The frozen holdout helps only if it is drawn from an external list and the protocol is fixed in advance.
5. **Baselines.** Missing: PySR (never run; a reviewer stops here), AI Feynman, DSR / uDSR, E2E / TPSR / NeSymReS, ESR,
   BSR, PySIPS, ERRLESS, VaSST, an LLM-SR method. gplearn is a strawman. BMS finished 25/40 runs under a 120 s cap, far
   below its normal budget. For linreg: only lasso / elastic net scored on *exact support*, which CV-lasso fails by design;
   missing SuSiE, BAS / mombf spike-and-slab, horseshoe, adaptive lasso / MCP, stability selection, knockoffs, L0Learn / abess,
   hierNet / glinternet for the interaction. Test R2 is equal (0.990 vs 0.989), so the only win is support size.
6. **Budgets.** Ours was tuned per suite; baselines run at defaults with different operator sets and a 120 s single-core cap.
   SRBench uses a fixed evaluation budget (1M) with tuned hyperparameters. Report recovery vs wall time curves.
7. **Calibration.** 0.90 coverage is measured on recovered runs only, on data simulated from the model's own noise term, for
   Laplace given the true structure. That is a check of nonlinear least squares, not of the method. What the code actually
   reported covered 0.64; g = N over-covers (0.96); NUTS 0.99. Nothing tests structure probabilities (is "P = 0.8" right 80%
   of the time?), post-selection coverage, misspecified noise, or BMA predictive intervals. autofe single-exp: 0.04.
8. **Lean scope.** It proves graph term = printed formula on the positive domain: a compiler check a CAS does too. It says
   nothing about fit, posterior, sampler or intervals. 117/198 certified; floats are certified as their decimals; no sin / cos.
9. **Noise term set by the user**, and benchmarks "may assume the right noise term": that is an oracle the baselines lack.

## 3. What we may have missed
- Uncited or under-used: ERRLESS (Feynman 116 + black-box under the SRBench protocol, corpus unigram prior: the bar for a
  Bayesian SR paper in 2026); PySIPS; ESR and Bartlett's "Priors for symbolic regression"; CADSR (BIC reward); iBART and
  2509.19710 (same group as VaSST: operator-induced forests); AI Descartes; DreamCoder for the macro library; model-selection
  study 2605.11233; Odrzywołek 2609.11210 says EML SR "remains beyond reach", which is the claim to beat on his own targets.
- Experiments that would carry the paper: (i) SRBench Feynman + Strogatz at noise 0 / 0.001 / 0.01 / 0.1 with PySR, Operon,
  BMS and ERRLESS at equal budget; (ii) grammar ablation, EML vs standard operators, same sampler and prior form;
  (iii) Odrzywołek's depth 2-6 targets: exact posterior vs his 100 / 25 / <1 / 0 %; (iv) structure calibration by
  simulation from the prior (SBC), plus coverage unconditional on recovery; (v) black-box PMLB sets against GP / XGBoost /
  TabPFN to earn the word "universal"; (vi) extrapolation error; (vii) chain agreement and missed-mass estimates.

## 4. Strongest defensible framing, and venue
What can be defended today: *a description-length posterior over small EML-encoded equation graphs, scored exactly, that
contains sparse linear regression, GLMs and power laws as proved special cases, returns a short list of equations with
probabilities and intervals, and emits a machine-checked certificate that the printed formula is the model.* EML's role is a
uniform encoding for the prior and the proofs, not a better search space; say so. Drop "Solomonoff induction" (use "MDL
prior over EML programs"), drop "universal approximator", and do not claim calibration beyond "nominal coverage given the
recovered structure". In its current state this is a **blog post or a workshop paper** (ML4PS / AI4Science), and a good one,
because the honest negative results and the Lean artefacts are interesting. A conference or TMLR paper needs the single
graph model to match the macro pipeline, PySR and SRBench in the tables, and the grammar ablation. Without those three, a
reviewer rejects on evaluation alone, whatever the novelty.
