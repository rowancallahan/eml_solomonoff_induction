# EML (exp-minus-log) symbolic regression: literature notes (as of 2026-12-20)

## 1. Source paper
Odrzywołek, "All elementary functions from a single operator", arXiv:2603.21852
(v1 23 Mar 2026, PNAS template, titled "...single binary operator"; v2 4 Apr 2026, plain article
format + summary paragraph, generic LLM disclosure). Section 4.3 (symbolic regression) is the SAME
text in v1 and v2: no change in method or numbers. https://arxiv.org/abs/2603.21852
Code: https://github.com/VA00/SymbolicRegressionPackage -> `EML_toolkit/EML_tree_training/`
(`PyTorch_v16_final/tree_prototype_torch_v16_final.py`, plus a technical note
`docs/EML_tree_training.tex`). Zenodo snapshot: doi:10.5281/zenodo.19183008.

eml(x,y) = exp(x) - Log(y) (principal complex log); grammar S -> 1 | x | eml(S,S).
Examples: e^x = eml(x,1); e = eml(1,1); ln x = eml(1, eml(eml(1,x),1)) (depth 3, K=7).
Shortest known RPN lengths: x*y 17, x+y 19, x^2 17, -x 15, 1/x 15, sqrt(x) >35, pi >53.

### 1a. Master formula as WRITTEN in the paper (eq. 6), univariate
Each input slot of each eml node = alpha_i + beta_i*x + gamma_i*f_child (bottom slots: alpha+beta*x).
Full binary tree of depth n: 2^n bottom slots x 2 coeffs + (2^n - 2) upper slots x 3 coeffs
= 5*2^n - 6 raw coefficients (14 at depth 2, 34 at depth 3). Constrained to the simplex
(alpha+beta+gamma=1) either by softmax of logits or by a "switch" reparam a=u, b=(1-u)v, c=(1-u)(1-v)
(bottom: a=w, b=1-w) -> 20 free params at depth 3. Depth-3 ln x fit with Mathematica NMinimize, then
round to simplex vertices -> exact ln x (notebook `Log_fit.nb`).

### 1b. What the PyTorch experiments ACTUALLY use ("v16" architecture; differs from eq. 6)
- Bivariate targets f(x,y). Variables enter ONLY at the 2^d leaves.
- Leaf j: 3 logits l_j, weights softmax(l_j / tau) over {1, x, y}; leaf value = w1 + w2 x + w3 y.
- Each eml node has 2 gate logits g (left, right): s = sigmoid(g/tau); input = s*1 + (1-s)*child.
  (s->1 selects constant 1, s->0 passes the child.) No x at internal nodes.
- Params: 3*2^d + 2*(2^d - 1)  (depth 2: 18, depth 3: 38, depth 4: 78, depth 6: 318).
- dtype complex128; output is complex, loss uses |pred - target|^2 (imag part penalized).
- NaN guards: blend real/imag parts separately with real s (avoids 0*inf in complex mult); if
  s > 1 - eps_float64 the input is set to exactly 1+0j; after every eml: nan_to_num(nan->0,
  +-inf->+-C) and clamp re/im to [-C, C] with C = 1e300 (code comment: clamping ~500 distorts EML).
- Loss = MSE + lam_inter * mean_levels(mean(relu(|v|-50)^2)), lam_inter = 1e-4
  (+ hardening terms below). Grad-norm clip 1.0. Adam lr 0.01.
- Phase 1 SEARCH: tau = 2.5 fixed, up to 6000 iters (9000 at depth 5-6).
  Leaves search when (plateau >= patience 4200 [6500] and best soft MSE < 1e-2) or iters exhausted
  or hard-eval (tau=0.01) MSE < 1e-20 on 3 consecutive evals (eval every 200 it).
- Phase 2 HARDENING (2000 [3000] iters), restart from best-soft checkpoint with fresh Adam:
  t = k/H; tau = 2.5 * (0.01/2.5)^(t^2); lr = 0.01 * max(0.01, (1-t)^2);
  + lam_ent(t)=0.02 t * mean(H(leaf probs) * u_leaf) + lam_bin(t)=0.02 t * mean(s(1-s) * u_gate),
  u_leaf = clip((1 - max p)/(2/3),0,1), u_gate = 1 - |2s-1| (uncertainty power 1).
  Early stop if hard MSE < 1e-20 on 10 consecutive evals (every 50 it once tau <= 0.2).
- NaN restarts: skip non-finite steps; after 50 consecutive, reload best soft state; give up at 100.
- LBFGS polish off by default. SNAP: argmax per leaf, gate = 1 if g >= 0 else 0. Success ("symbol_success") = snapped train MSE < 1e-20; "fit_success" < 1e-6 (same counts).
- Data: 21x21 grid on [1,3]^2 (441 pts; points with non-real target dropped -> 378 at depth 5);
  held-out 4000 uniform pts on [0.5,5]^2.
- Inits (logits ~ N(0,1) then shifts): biased (+2 on leaf "1", +4 gates), uniform (+4 gates),
  xy_biased (+1 on x,y, +4 gates), random_hot (+3 on random leaf logit; gates +3, or -3 w.p. 0.25).

### 1c. Targets and results (EML self-compositions, so exactly representable)
| d | tree | closed form | blind success |
|---|------|-------------|---------------|
| 2 | eml(1, eml(y,x)) | e - ln(e^y - ln x) | 32/32 (100%) |
| 3 | eml(eml(1,eml(y,x)),1) | e^e/(e^y - ln x) | 17/64 (26.6%) |
| 4 | eml(1,eml(eml(1,eml(x,y)),1)) | ln(e^x - ln y) | 15/64 (23.4%) |
| 5 | eml(1,eml(eml(1,eml(1,eml(x,y))),1)) | ln(e - ln(e^x - ln y)) | 2/128 (1.6%) |
| 6 | eml(1,eml(eml(eml(1,eml(eml(x,y),1)),1),1)) | e - y exp(e - e^x) | 0/128 (paper: 0/448) |
Paper text: ">1000 runs: 100% d=2, ~25% d=3-4, <1% d=5, 0 of 448 at d=6". Successful snaps give
MSE ~1e-32. Warm start from the true tree + N(0,12^2) logit noise: 4/4 recover at d=5 and d=6.
Many d=5/6 failures hit the NaN-restart limit (30/64, 56/64 for random_hot).

## 2. Follow-up work on EML (Mar-Dec 2026)
- Gupta & LaGrow, "Architecture-induced recoverability bias in differentiable SR" arXiv:2604.23256
  (v2 May 2026). Depth-3; compares eq.6 (softmax{1,x,f}, 42 params), v16 (38), hybrid (44); same
  protocol (Adam 1e-2, tau 2.5 -> 0.01). Recovery 0% <-> 100% on the same target depending on
  architecture; balanced trees NEVER recovered (0/3776); the one-hot snap is the main failure point
  (77% reach soft loss < 0.01, only 32% survive the snap). exp-amplified left input vs 1/y-attenuated
  right input drives gradient asymmetry. Fix: train several architectures, select by held-out RMSE.
  Code: https://github.com/ChakshuGupta13/lab
- Germany, Abdo, Bakarji, "EML trees are universal approximators" arXiv:2606.23179. Proves W^{k,inf}
  approximation; uses a parametric atom a e^{bx+c} + d ln(e y + f) (6 params/node), Adam + LBFGS,
  multi-restart; fits rather than exact symbolic recovery.
- Odrzywołek, "Diversity of EML-type operators" arXiv:2609.11210 (Sep 2026). Catalogue of variants
  (EDL, -eml(y,x), ternary T(x,y,z) with T(x,x,x)=1, no constant needed), common misconceptions;
  says SR "remains beyond reach"; proposes Möbius-layer nets with activation eml(x,1/x).
- Stachowiak, "Algebraic structure behind Odrzywołek's EML operator" arXiv:2604.23893: EML =
  M(f(x), f^-1(y)) with M an anti-associative "subtraction" behind an abelian group; gives a
  generic derivation chain and other operator families (cos - arccos, tanh - artanh, ...).
- Carney, "Inexpressibility in Exp-Minus-Log" arXiv:2605.01636: EML numbers = Chow's EL numbers,
  all computable; Chaitin's Omega not expressible.
- R. Smith (Style Warning blog), "Not all elementary functions can be expressed with exp-minus-log"
  https://www.stylewarning.com/posts/not-all-elementary/ : Khovanskii topological Galois theory;
  roots of general quintics (algebraic functions, in the differential-algebra definition of
  "elementary") are not EML terms. The paper's scope is the 36-button calculator basis.
- Asanuma, "EML-CD" arXiv:2606.05942: causal discovery; node = sigmoid(gamma/tau) eml(l,r) +
  (1 - sigmoid) l, affine leaves, gate temperature annealed 1 -> 0.02 (post-hoc hardening of a
  soft-trained tree destroys fit); clips exp input to [-2,2], log arg >= 0.5. Notes a Bayesian
  extension as future work.
- Ipek, arXiv:2604.13871 (hybrid DNN + EML head) WITHDRAWN v2 ("fundamental limitation in EML
  method"); companion 2604.13873 (battery characterization) reports a depth penalty.
- Others: 2605.02972 (biology), 2605.08130 (antiderivatives), 2609.17903 (analog HW); HN thread 47746610.
- Software: PyPI `exp-minus-log` 0.1.1 (May 2026) https://pypi.org/project/exp-minus-log/ ; also
  eml-sr, emltree, eml-math, mleml. Rust: eml-core https://docs.rs/eml-core , OxiEML
  https://github.com/cool-japan/oxieml (Adam over topologies + complexity penalty). JS: monogate.
  MathWorld: https://mathworld.wolfram.com/EMLOperator.html ; Wikipedia pages
  "EML (mathematical operator)" (nominated for deletion) and "Exponential-Minus-Logarithm".
- Gap: no Bayesian/SVI/relaxed-Bernoulli/Gumbel treatment of EML trees found (alphaXiv + web).

## 3. Bayesian and differentiable SR: state of the art (1-2 lines each)
- BSR, Jin et al. 2019 arXiv:1910.08892: linear combination of K trees, tree prior, RJ-MCMC over
  structure, OLS for coefficients.
- Bayesian Machine Scientist, Guimerà et al. Sci. Adv. 2020: MCMC (parallel tempering) over
  expressions, description-length posterior, prior learned from a corpus of Wikipedia equations.
- VaSST, Roy, Dey, Mallick arXiv:2602.23561 (Feb 2026): closest template for our idea. Full binary
  skeleton depth D; expansion e ~ Bernoulli(alpha (1+depth)^-delta) (alpha=.95, delta=2), operator and
  feature ~ Cat with Dirichlet priors; mean-field q with Binary-Concrete / Gumbel-softmax relaxation,
  NIG-marginalized linear head over K=3 trees, AdamW 5e-5, 2000 steps, tau 1 -> 0.5; then sample
  H=2000 hard trees from q and rank by RMSE. Beats BMS/BSR/gplearn on Feynman.
- Deep Variational Inference SR arXiv:2605.01067 (May 2026); Bayesian SR via SMC posterior sampling
  arXiv:2512.10849; Bayesian SR with entropic RL arXiv:2608.09617 (Mila, Aug 2026); GFN-SR
  arXiv:2312.00396 (GFlowNets sample expressions proportional to reward).
- EQL (Martius & Lampert 2016; Sahoo et al. ICML 2018): fixed-op layers, L1 then thresholding;
  Kim et al. 2020 use L0 / hard-concrete gates (Louizos et al. 2018) - the relaxed-Bernoulli gate idea.
- DSR (Petersen et al. ICLR 2021) RNN + risk-seeking policy gradient; uDSR (Landajuela 2022);
  DySymNet (ICML 2024) / MetaSymNet (AAAI 2025) adapt the symbolic network structure.
- Transformers: SymbolicGPT (2021), NeSymReS (Biggio 2021), E2E (Kamienny 2022), TPSR (MCTS-guided
  decoding, 2023). PySR (Cranmer 2023) remains the strong GP baseline. LLM-guided SR is the 2026
  trend (LLM-SR, RISR 2610.11387, L2G-SR 2610.20685, GP + LLM 2612.26359).
- DARTS relaxations give unstable discrete picks (Zela et al. 2020), as with the EML snap bottleneck.

## 4. Width, multivariable, ODEs (Dec 2026)
### 4a. EML with several variables / width / ODEs
- Germany-Abdo-Bakarji 2606.23179: the W^{k,inf} universality proof is d-dimensional on (0,1]^d, but width
  comes from INSIDE one deep tree (EML-built multivariate polynomials x approximate partition of unity, with
  stated size/depth bounds). The experiments are univariate only (depth 3/4/5 = 42/90/186 params). No
  sum-of-trees model, no Bayesian treatment. https://arxiv.org/abs/2606.23179
- EML-CD 2606.05942: the ONLY EML model with several variables that we found. It is additive:
  X_j = sum_{i in pa(j)} softplus(a_ji) T_ji(X_i) + eps, with one univariate depth-2/3 tree per edge (no
  interactions). An "Interaction-EML" variant puts pairwise affine leaves in. Edges are chosen by greedy
  R^2 with an acyclicity check; the Bayesian SCM is left as future work. This is the closest thing to our
  width layer, but it uses point estimates. https://arxiv.org/abs/2606.05942
- v16 PyTorch code (Sec. 1b) is already bivariate at the leaves. OxiEML's README claims "SINDy-style
  ODE/PDE discovery" and multi-output SR (README only, unverified). https://docs.rs/crate/oxieml/latest
- CORRECTION (see notes/nn_parallel.md Sec. 5): Erez arXiv:2605.02972 (May 2026) DOES use EML as a grammar for
  reduced nonlinear ODEs (exhaustive enumeration, held-out MSE; not Bayesian).
- Searches on alphaXiv and the web found NO paper on (i) sums or ensembles of EML trees with gating,
  (ii) EML for ODE discovery, or (iii) any Bayesian EML model with several variables.
### 4b. Width = sparse sum of trees (Bayesian precedents)
- BART (Chipman-George-McCulloch 2010): sum of m small trees, each kept small by a regularizing prior.
  This is the template for "many shallow trees" (Infinite BART 2511.20087 puts a prior on m).
  BSR (Jin 2019, Sec. 3) is the symbolic version: K trees + OLS head.
- BGNLM (Hubin-Storvik-Frommlet, JAIR 2021) applied to SINDy (Hubin 2507.06776): spike-and-slab
  gamma_jk ~ Bern(pi_k) over GENERATED nonlinear features (compositions, products, sin/cos, fractional
  polynomials), Jeffreys prior on beta, genetic mode-jumping MCMC, median-probability model.
  Tested on Lorenz / linear-3D / hybrid 3D, giving power/FDR vs noise curves. This is the nearest
  non-EML analogue of our layer 2: a Bayesian gated sum of searched features.
  https://arxiv.org/abs/2507.06776
- Priors for how many trees: IBP (Griffiths-Ghahramani 2005); cumulative shrinkage process CUSP
  (Legramanti-Durante-Dunson, Biometrika 2020), a spike-and-slab whose spike mass grows with the
  column index; generalized CUSP 2303.00473. Ordered shrinkage = stick-breaking over tree slots.
  Inherited local shrinkage for functional-form discovery 2611.06847.
### 4c. Bayesian / sparse SINDy, SOTA
- Hirsh-Barajas-Solano-Kutz, R. Soc. Open Sci. 2022: Bayesian SINDy with spike-and-slab and
  regularized horseshoe, fit by MCMC on Lotka-Volterra (lynx-hare) and others. E-SINDy (Fasel et al.,
  Proc. R. Soc. A 2022): bagging and inclusion probabilities. KBASS 2310.05387: kernel smoother +
  spike-and-slab via EP-EM. Recovers VdP, Lorenz-96, Burgers, KS and Allen-Cahn from 10-12 points at up
  to 20% noise, where SINDy needs 5-240x more data. https://arxiv.org/abs/2310.05387
- 2026 work: Bayesian model averaging SINDy 2604.10854; PSI-SINDy (post-selection inference)
  2610.11486; identifiability/UQ study 2612.22495; AC-SINDy 2604.18889 (an arithmetic-circuit
  sum-of-products in place of the library, with gradient pruning; Lorenz coefficients only approximate).
  SINDy-KANs 2603.18548; AutoSINDy 2605.09696. No hard-concrete gated SINDy turned up; EQL with L0
  gates (Kim 2020) is the closest.
- Dynamical SR: ODEFormer (ICLR 2024) introduced ODEBench (63 ODEs: 1-4D, 4 chaotic, 2 initial
  conditions each). Metric: % with R^2 > 0.9 on reconstruction AND on a new initial condition.
  ODEFormer has the best average, PySR wins only on clean data, and generalization accuracy is about
  half of reconstruction for every method. All methods fail on chaotic systems. Benchmarks: MDBench
  2509.20529, SysBio-SR 2611.34106. https://arxiv.org/abs/2310.05573
### 4d. Exact-recovery numbers for positioning (not comparable across benchmarks)
- SRBench 1.0 Feynman (116 problems): best was AI Feynman at about 56% symbolic solutions with no noise,
  33% / 13% / 0.7% at higher noise. SRBench 2.0 (2505.03977) has 24 datasets; "no method dominates".
- SRSD-Feynman, rerun in ParFam 2310.05537: PySR 90% (easy) / 62.5% (medium) vs uDSR 66.7% / 40%.
  FastSRB 2508.14481: PySR goes from 26.7% to 44.7% on 120 SRSD problems with the better protocol;
  TiSR reaches 69.4%.
- LaSR 2409.09359: 66/100 Feynman vs PySR 59/100. LLM-SRBench 2504.10415 (LSR-Transform,
  GPT-4o equivalence judge): LLM-SR 31.5%, LaSR 12.6%, PySR 8.1% symbolic accuracy.
- Takeaway: the targets we care about (x^2, Newtonian gravity, LV, damped oscillator, logistic) are
  "easy" tier. Report exact-recovery % against PySR plus SINDy/Bayesian SINDy on the same data, and on
  ODEs add the ODEBench-style new-initial-condition test.
