# Related work (draft section; keys refer to `notes/ideas.bib`)

**Symbolic regression by search.** Genetic programming has been the default engine since \cite{koza1994gp} and \cite{schmidt2009distilling}; current systems are
PySR \cite{cranmer2023pysr} and Operon \cite{burlacu2020operon}, with gplearn as the plain baseline, compared in SRBench \cite{lacava2021srbench} and surveyed in \cite{makke2024survey}.
They return a Pareto front of accuracy against size. Size is a hand-set complexity count, constants are fitted by nonlinear least squares \cite{kommenda2020nls}, and no
probability is attached to a formula. The problem is NP-hard \cite{virgolin2022nphard}, so every method, ours included, is a heuristic search. Our method differs in the
objective, not the hardness: the score is a posterior, 2^-bits(G) times a marginal likelihood, so one number trades fit against length and the trade-off is not tuned per data set.
On our suites PySR is ahead on Nguyen (31/36 against 19/36) and behind on the noisy classic laws (143/240 against 212/240); these are our runs with a 120 s cap, not published numbers.

**Sparse regression over a fixed library.** SINDy \cite{brunton2016sindy}, SISSO \cite{ouyang2018sisso}, FFX \cite{mcconaghy2011ffx} and autofeat \cite{horn2019autofeat}
build a feature library and select a sparse linear combination; Bayesian versions put sparsifying priors on the coefficients \cite{hirsh2022sparsifying}. They are fast and
exact when the truth is in the library and fail silently when it is not. Our pool of roots plays the role of the library, but it is generated from the grammar, grows during
the run, and carries inner constants that are fitted, which a fixed library cannot do. The price is time: seconds for SINDy and SISSO against tens of seconds for us.

**Bayesian variable selection.** With only leaf roots our model reduces to Bayesian linear variable selection: spike-and-slab \cite{mitchell1988spike,george1993ssvs},
g-priors and their mixtures \cite{zellner1980posterior,liang2008mixtures,fernandez2001benchmark,bayarri2012criteria}, Bayesian model averaging \cite{raftery1997bma,hoeting1999bma},
and SuSiE \cite{wang2020susie}. We use the same closed-form evidence (g = N) and the same kind of locally informed sampler \cite{zanella2020informed}; adaptive and
importance-tempered schemes for very large p exist \cite{griffin2021search,zanella2019tgs}. On linear data we match spike-and-slab on support recovery and are not better;
the difference is that non-linear roots compete in the same posterior. The fixed g is a known weak point (bounded Bayes factors at low noise) \cite{liang2008mixtures}.

**Bayesian symbolic regression.** The Bayesian machine scientist \cite{guimera2020bms} samples expression trees by MCMC with a prior learned from an equation corpus and
BIC as the evidence \cite{schwarz1978bic}; \cite{jin2019bsr} put a prior on trees and sample with reversible jumps \cite{green1995rjmcmc}. Exhaustive symbolic regression
scores every expression up to a size by description length \cite{bartlett2023esr,bartlett2023priors}. GFlowNet and entropic-RL samplers target a distribution over
expressions with a learned policy \cite{li2023gfnsr,boussif2026bayesian}. We are closest to BMS. The differences: the prior is a Kraft-normalised prefix code rather than a fitted
corpus prior; constants are marginalised by Laplace's method \cite{tierney1986laplace,kass1995bayes} with a g-prior instead of BIC; the noise family is chosen by evidence; and the
state is a sum of roots under an optional exp top, which gives closed-form scores for most moves. BMS is still ahead of us on SRBench at 1% noise in strict solution rate
(0.315 against 0.148 on a 54-problem subset), mainly because we do not snap constants.

**Description length and the single operator.** The code-length prior follows MDL \cite{rissanen1978mdl,barron1998mdl,grunwald2007mdl}. The grammar rests on the
observation that eml(x, y) = exp(x) - ln(y) with the constant 1 generates the elementary functions \cite{odrzywolek2026eml}; EML trees are universal
approximators \cite{germany2026universal}, gradient training of them is fragile \cite{gupta2026recoverability}, and their constants are a strict subset of closed-form
numbers \cite{carney2026inexpressibility,chow1999closed}. A single operator makes "program length" unambiguous, which a mixed operator set with hand-set costs does not.
In practice our headline grammar adds macro operators with their own bit costs, so the single-operator claim holds for the reference prior, not for the code that is run.

**Universal induction.** Solomonoff induction weights every program of a universal machine by 2^-length \cite{solomonoff1964a,solomonoff1964b,solomonoff1978complexity}
and is incomputable \cite{li2019kolmogorov,hutter2005uai}. Computable variants bound time: Levin search \cite{levin1973universal}, the Speed Prior \cite{schmidhuber2002speed,filan2016speed} and
OOPS \cite{schmidhuber2004oops}. Our prior is of this bounded kind, over a class that is not Turing-complete at fixed depth; closed-form maps reach Turing power only under
iteration \cite{koiran1999closed,siegelmann1995computational}. What we can claim is the minimum-complexity bound of \cite{barron1991minimum}: risk at most the best trade-off of
code length over N and approximation error, which with universal approximation gives consistency. We do not claim Solomonoff's dominance over all computable predictors.

**Amortised and neural methods.** Deep symbolic regression trains a policy per data set \cite{petersen2021dsr,landajuela2022udsr}; NeSymReS and end-to-end transformers
are pretrained on synthetic equations \cite{biggio2021nesymres,kamienny2022e2e}; AI Feynman uses a neural fit to find separability and units structure \cite{udrescu2020aifeynman,udrescu2020aifeynman2}.
TabPFN amortises Bayesian prediction under a synthetic prior and returns no formula \cite{hollmann2025tabpfn,muller2022pfn}. On our tests TabPFN is accurate inside the
training box (NRMSE 0.03) and fails outside it (1.6), where a recovered formula does not (0.07). A neural proposal added to our sampler gave no gain, because few of our
failures at that budget were search failures. On real data without a known formula no method here, including ours, extrapolates (R^2 near 0), and ours can blow up.

**Verification.** AI Descartes and AI Hilbert check candidate formulas against background axioms \cite{cornelio2023aidescartes,corywright2024aihilbert}. We check a
different thing: a Lean 4 \cite{demoura2021lean4,mathlib2020} proof that the reported equation equals the fitted graph and lies in the stated class. Neither the fitted
numbers nor the posterior are certified, and equivalence of elementary expressions is undecidable in general \cite{richardson1968undecidable}.
