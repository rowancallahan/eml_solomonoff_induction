# Idea bank (branch `ideas`, cut from graph-v2 05194ce, code fbadc8b)

Nothing here was run. No code was changed. Citations are keys into `notes/ideas.bib`; every entry there was checked against alphaXiv or a web search
(entries that could not be confirmed carry `note = {UNVERIFIED ...}` and are flagged in the text).

**UNVERIFIED fields (11 entries; the paper itself was confirmed in every case).** DOI not shown by any source: `kaufman1975varpro`, `tate2009eqsat`, `wallace1987mml`,
`madigan1994occam`, `jorgensen1987edm`, `lange1989robust`, `koiran1999closed`, `nelder1987eql`, `good1953population`. Co-author not confirmed: `gupta2026recoverability` (LaGrow). Dropped: arXiv 2512.10849 (cited in literature.md; could not be identified by any search).
Verification read search-result records; DOIs were not resolved (crossref and arxiv APIs are blocked here). Venues of arXiv-only entries and some first names were not tool-confirmed.

**Format per idea.** *What* / *Code* (where it lands in `graph_eml.py`, to be done by the owning runner, not here) / *Effect, cost* (my guess, not a measurement) /
*Test* / *Cites*.
**Default surrogate test ("mini-set")**: `bench_mini.py` of neural-init: 40 rand-bench DEV draws (seeds 50000-50039) + 20 classic laws (1% noise, seed 0), 30-60 s per
case, always with an A/A control (same code, other chain seed): the A/A spread there was +9/-8 cases in lp, so smaller differences are noise. DEV seeds only.

**What the notes already rule out** (do not re-run without a new angle):
- Variable projection with Kaufman's Jacobian lost 34-63 of ~550 fits to -inf (speed.md).
- Rao-Blackwellised masses, NUTS on constants, a mixture predictive: no gain in the headline (infer_rb.md). The error is search bias, not Monte Carlo variance.
- Neural first guess: inside A/A noise because only 2 of 38 mini-set cases are search misses (neural_init.md).
- Zellner-Siow: ranks the truth better at 1% noise, but makes the top mass bin over-confident because unscored truths get no mass (structure_mass.md).
- SVI / soft relaxations: dead (literature.md; same failure reported by \cite{gupta2026recoverability}).
- The sampler already has locally informed proposals \cite{zanella2020informed} and two temperatures.

---

## 1. Time: exact LM rescoring is ~60% of a fit; p = 100 LogNormal / Poisson needs 6-10 GB

**S1. Delayed acceptance on the fast score.** (ours, builds on \cite{christen2005delayed})
*What*: two-stage Metropolis-Hastings. Stage 1 accepts or rejects with the fast (working-response) evidence; only survivors get the exact LM fit, and stage 2 corrects
with the ratio exact / fast. The chain keeps the exact posterior \cite{christen2005delayed}.
*Code*: `Chain.mh` and the callers that now go `state -> fit` for every proposal (`informed`, `block`, `wrap`); stage 1 uses `dfast` / `pre`.
*Effect, cost*: exact fits drop by about the stage-1 rejection rate. If 60% of time is LM and stage 1 rejects 2/3, that is ~40% less wall time. Delayed acceptance never
raises the acceptance rate, so it loses where fast and exact scores disagree (free inner constants). ~10 lines.
*Test*: mini-set; log exact fits per accepted move and time to within 0.5 nat of the best lp. Also the correlation of fast and exact log ratios per move type: below ~0.8 the idea is dead for that move.
*Cites*: \cite{christen2005delayed}.

**S2. Race the LM fits (successive halving).** (ours, builds on \cite{jamieson2016nonstochastic})
*What*: speed.md shows 28-43% of fits hit `max_nfev` and take ~85% of LM time, half of them ending rank-deficient. Treat the candidate structures of one pool build as
arms: give each one LM chunk, keep the best half by current evidence, repeat \cite{jamieson2016nonstochastic,li2018hyperband}.
*Code*: `Model.build` (refit of singles / pairs) and `Model.state` (the NST = 4 starts are 4 arms). Extends the "LM in chunks of 10" variant of `fitfast.patch`.
*Effect, cost*: up to 2-4x on pool builds. Risk: a slow starter that would have won is dropped; the halving rule is a heuristic, so this only belongs in pool building
(proposal side), never in the MH target. ~15 lines.
*Test*: fit-level replay as in speed.md (500 recorded fits x 4 problems): time, and the count of fits that were best under full LM but dropped.
*Cites*: \cite{jamieson2016nonstochastic,li2018hyperband,kommenda2020nls}.

**S3. Exact forward-mode Jacobian in one pass.**
*What*: `jac` uses finite differences: one design evaluation per free constant. Forward-mode dual numbers through `ev` give all columns in one tree walk and remove
the 1e-7 step error that feeds the rank test \cite{baydin2018ad}. Operon gets its speed from this kind of flat, batched evaluation \cite{burlacu2020operon}.
*Code*: `ev`, `Model.fit.jac`.
*Effect, cost*: `ev` calls per LM step fall from n+1 to ~2 (57.8 M calls and 77 s in the profile). Maybe 15-25% of fit time. ~15 lines; more if `ev` has to be vectorised over tangents.
*Test*: fit-level replay; assert max |J_dual - J_fd| small on 100 recorded fits before timing.
*Cites*: \cite{baydin2018ad,burlacu2020operon,kommenda2020nls}.

**S4. Variable projection, second attempt, restricted.**
*What*: the linear part (a, b) is separable only when the residual is linear in eta: (normal, top 0) and (lognormal, top 1). There the projected problem has only the
inner constants \cite{golub1973varpro,golub2003separable}. The failed attempt used Kaufman's approximation \cite{kaufman1975varpro} on every family. Retry with the
full Golub-Pereyra Jacobian, only on the two separable cases, and fall back to joint LM on rank loss \cite{oleary2013varpro}.
*Effect, cost*: fewer iterations and fewer bad starts (the b's no longer need a start). Honest prior: it already lost once; rank this low. ~20 lines.
*Test*: fit-level replay; count finite -> -inf and worse-by-1-nat. Kill if either exceeds the base.
*Cites*: \cite{golub1973varpro,golub2003separable,kaufman1975varpro,oleary2013varpro}.

**S5. Screen before the pair tables (memory at p = 100).**
*What*: the 6-10 GB comes from pair tables over the whole pool for non-Normal families. Marginal-likelihood screening keeps the true inputs with high probability at
far lower cost, also for GLMs \cite{fan2008sis,fan2010sisglm}. Build pair tables only over the top m singles (m ~ N / log N) plus a streaming top-k of pairs.
*Code*: `Model.build` (`scan`, `gram`), the p > 12 path.
*Effect, cost*: memory from O(pool^2) to O(m^2). Risk: an input that only matters inside a pair (pure interaction) is screened out; `p500_n50_int` is already 0/42, so nothing is lost there but nothing is fixed either.
*Test*: stress `p100` LogNormal and Poisson, 2 DEV seeds: peak RSS, time, exact support. Not in the mini-set (too small p).
*Cites*: \cite{fan2008sis,fan2010sisglm}.

**S6. Data tempering: score on few rows first.** Ours, builds on \cite{delmoral2006smc}: anneal over the number of rows, as the structure-discovery sampler of \cite{saad2023smc} does; details under D2. The `rows` patch already showed that 300 rows are enough for screening.
*Cites*: \cite{delmoral2006smc,saad2023smc,neal2001ais}.

## 2. Search: misses at depth >= 3 and at p > 12; the exp top never flips in fast phase 1; Coulomb needs a 2-step move

**D1. More temperatures, non-reversible swaps.**
*What*: `run` uses betas = (1, 0.4). Non-reversible parallel tempering with an adapted ladder moves states between hot and cold in O(rungs) instead of O(rungs^2)
swaps \cite{syed2022nrpt}; the classical scheme is \cite{swendsen1986replica,hukushima1996exchange}.
*Code*: `run(betas=...)`, the swap step; `lw(T, beta)` already tempers the proposal.
*Effect, cost*: helps only if misses are barrier-limited. The top-flip miss is: the exp top is a different mode. Cost is linear in rungs; hot rungs could run on fast scores
with the exact score only at swap time (that is S1 applied to rungs). Calibration notes say 5x sweeps and 2x chains found 0/12 on Planck + relativistic, so do not expect depth gains.
*Test*: the 9 search misses of `final_gap.jsonl` + 3 lost Poisson runs: recovered / 12 at equal wall time, 4 rungs vs 2.
*Cites*: \cite{syed2022nrpt,swendsen1986replica,hukushima1996exchange}.

**D2. SMC sampler over a data / temperature path.**
*What*: particles = states; the target sequence is prior x likelihood on the first n_t rows (or likelihood^beta_t), with reweight, resample and a few MH moves per
step \cite{delmoral2006smc,neal2001ais}. The same design found Gaussian-process kernel structures faster than MCMC \cite{saad2023smc}. It gives an evidence
estimate and structure masses that do not depend on one chain mixing.
*Code*: a driver around `Model` and the existing moves; no change to scores.
*Effect, cost*: early steps cost N_t / N of a full fit (ties to S6). Risk: particle collapse when one row count changes the MAP by hundreds of nats; needs adaptive steps by effective sample size. ~40 lines, new file.
*Test*: mini-set at equal wall time: strict recovery, and Brier of family mass on the 20 classic cases.
*Cites*: \cite{delmoral2006smc,neal2001ais,saad2023smc,saad2019synthesis}.

**D3. A reversible top-flip move with a matched root proposal.** (ours, builds on \cite{green1995rjmcmc})
*What*: flipping the top alone almost always lowers lp because the roots were fitted for the other link. Propose (top', roots') jointly: roots' drawn from top'-space
pool tables given nothing (an independence proposal from the other top's greedy path), reverse probability from the current top's tables, exact MH. This is a
dimension-changing move in the sense of \cite{green1995rjmcmc}; the grow / prune / change design of Bayesian CART is the template \cite{chipman1998cart}.
*Code*: extend `wrap` (it already wraps / unwraps the output in exp) with a `block`-style table draw; `qto` shows how to sum the proposal probability over labels.
*Effect, cost*: targets the 3 Poisson runs lost in fast phase 1 and LogNormal-like classics. Cheaper alternative with the same effect: run phase 1 once per top and start chains from both (no new move, 2x phase-1 cost).
*Test*: the 3 lost Poisson runs + classic cases whose truth has top 1: flips accepted per 100 proposals, recovered count.
*Cites*: \cite{green1995rjmcmc,chipman1998cart}.

**D4. Two-step proposals with one accept.**
*What*: Coulomb needs two moves whose intermediate state is bad. Options: (a) tempered transitions: heat, move, cool inside one proposal \cite{neal1996tempered};
(b) multiple-try Metropolis: draw k candidates, pick by weight, correct with k-1 reference draws \cite{liu2000mtm}; (c) shotgun search over the 2-neighbourhood on fast scores,
used only to feed the pool \cite{hans2007sss}.
*Code*: `block` already replaces 2 roots by a pair; (c) widens its table to 2-step neighbours ranked by `dfast`. (a) and (b) wrap `Chain.mh`.
*Effect, cost*: (c) is cheap and keeps exactness because the pool only shapes proposals at a rebuild boundary. (a) costs 2 x ladder exact fits per proposal: too slow here unless on fast scores.
*Test*: the gap set (4/9 today): recovered / 9 at equal time.
*Cites*: \cite{neal1996tempered,liu2000mtm,hans2007sss,zanella2020informed}.

**D5. Sparse-regression initialisers for p > 12.**
*What*: at `p500_n50` LogNormal the true graph is 36 nats above the reported MAP and was never scored. Start chains from (a) best-subset by coordinate descent +
local swaps \cite{hazimeh2020fast}, or mixed-integer best subset for small k \cite{bertsimas2016best}; (b) SuSiE's iterative single-effect fit in the working space of each top \cite{wang2020susie};
(c) for interactions, pairs under a heredity rule \cite{bien2013hierarchical}. Mixed-integer formulations of symbolic regression itself exist \cite{cozad2018global,austel2017globally,cozad2014alamo} but scale to small trees only.
*Code*: `Model.greedy` (forward selection on fast scores, top 0 only) -> add top 1 and a swap-improved subset; fixes the crash at `graph_eml.py:373` on the way.
*Effect, cost*: should recover the `p500_n50` LogNormal cells (0/8) since spike-and-slab on log y gets 6/8. Cost ~1 s per start. ~15 lines.
*Test*: sweep cells `p500_n50` LogNormal / Poisson SNR 10 and 50, DEV seeds 0-1: exact support, lp of start vs lp of truth.
*Cites*: \cite{hazimeh2020fast,bertsimas2016best,wang2020susie,bien2013hierarchical,cozad2018global,austel2017globally}.

**D6. Decompose before searching (separability tests on a smooth surrogate).** (ours, builds on \cite{udrescu2020aifeynman})
*What*: AI Feynman fits a neural net and tests it for additive / multiplicative separability, symmetry and compositionality, then recurses on smaller
problems \cite{udrescu2020aifeynman,udrescu2020aifeynman2}. Depth >= 3 targets are often products of shallow parts. Use TabPFN as the surrogate (in-distribution NRMSE 0.03, no training) \cite{hollmann2025tabpfn}.
*Code*: a pre-pass that proposes sub-problems; their MAP roots are added to the pool (`Model.build(keep=...)`). Scores unchanged.
*Effect, cost*: could lift depth-3/4 recovery where the factorisation is clean; useless under 5% noise if the surrogate error exceeds the separability signal. TabPFN adds a heavy dependency and seconds per call.
*Test*: 20 DEV draws with true depth >= 3: is the true root (or a factor) in the pool, with vs without (pool holds 0.35 of true roots at depth >= 3 today).
*Cites*: \cite{udrescu2020aifeynman,udrescu2020aifeynman2,hollmann2025tabpfn}.

**D7. Library learning: pay for a macro once.**
*What*: compress the MAPs found so far into reusable sub-graphs whose definition cost is paid once and whose use costs a pointer \cite{ellis2021dreamcoder,bowers2023stitch}.
The prior stays a code (library + program). Effective depth of a depth-4 target with a depth-2 macro is 2.
*Code*: `bits` (already charges a pointer for a repeated constant-free subgraph within a state) -> a corpus-level table; `grammar` / `library` generate with macros.
*Effect, cost*: the macro grammar already matches v2 on classic (211 vs 212), so the gain is in depth >= 3 and in a cleaner prior story. Risk: macros learned on DEV leak the benchmark's families into the prior; must be learned on prior draws or an outside corpus.
*Test*: learn macros on 500 prior draws (seeds >= 10^9), then mini-set depth >= 3 stratum.
*Cites*: \cite{ellis2021dreamcoder,bowers2023stitch,guimera2020bms,bartlett2023priors}.

**D8. Evolution as a pool feeder.**
*What*: run a small GP population (crossover between the chains' own roots) and add its best subtrees to the pool at a rebuild boundary \cite{burlacu2020operon,cranmer2023pysr}.
Neural-guided seeding is the same pattern \cite{mundhenk2021seeding}.
*Effect, cost*: cheap diversity for depth >= 3; no posterior guarantee is lost if the pool changes only at stage boundaries. Unprincipled; a fallback if D4c / D6 fail.
*Test*: gap set, pool hit rate of the true root.
*Cites*: \cite{burlacu2020operon,cranmer2023pysr,mundhenk2021seeding}.

**D9. Exhaustive enumeration with semantic dedup as ground truth.**
*What*: enumerate all graphs up to a bit budget, dedup by function, score all \cite{bartlett2023esr,kammerer2020exhaustive}. Not a method for the headline (cost grows
exponentially), but it gives the exact posterior at small budgets, so search misses and mass errors can be separated on more than the tiny set of sampler-check.
*Test*: 10 one-input DEV draws; compare top-5 masses with the chain's.
*Cites*: \cite{bartlett2023esr,kammerer2020exhaustive,virgolin2022nphard}.

## 3. Noise: constants are not snapped; g = N evidence is flat below ~4% noise

**N1. Replace fixed g by a mixture with a closed form.**
*What*: with fixed g the Bayes factor stays bounded as the fit becomes exact (the "information paradox"), which is the flat evidence seen below 4% noise.
Mixtures of g fix it: hyper-g and hyper-g/n have closed forms, Zellner-Siow needs a 1-D integral \cite{liang2008mixtures,zellner1980posterior}; the "robust" prior
is closed-form and meets the stated criteria \cite{bayarri2012criteria}. Empirical-Bayes g is the cheapest version \cite{george2000calibration}. For the Poisson / exp top use the GLM versions \cite{li2018mixtures}.
*Code*: `Model.lev` (one function; noise-ebg already swaps it).
*Effect, cost*: EB-g + snapping already helps on the noise branches. The calibration warning stands: any prior that ranks the truth higher also gives missed truths mass ~0, so pair with C4. ~5 lines.
*Test*: classic at 1% and 5%: number of failures where truth < MAP in lev (22/30 under g = N, 12/28 under ZS); Brier of family mass.
*Cites*: \cite{liang2008mixtures,bayarri2012criteria,george2000calibration,li2018mixtures,zellner1980posterior,fernandez2001benchmark}.

**N2. Price a constant by the precision the data support, then snap when a short code is cheaper.** (ours, builds on \cite{wallace1987mml} and \cite{rissanen1983integers})
*What*: a float costs 0.5 log2 N bits whatever its Fisher information. The minimum-message-length cost of a real is about log2(prior range / posterior sd) \cite{wallace1987mml};
MDL gives the same first-order term \cite{rissanen1978mdl,barron1998mdl}. A rational p/q costs a universal integer code for p and q \cite{elias1975universal,rissanen1983integers}.
Snap when code(p/q) + misfit < float cost. AI Feynman 2.0 snaps by description length this way \cite{udrescu2020aifeynman2}.
*Code*: `Model.polish` (greedy rational replacement), constants `CF`, `CR`; candidates = continued-fraction convergents inside the Laplace interval.
*Effect, cost*: the SRBench strict rate at 1% noise is 0.148 against BMS 0.315, mostly unsnapped constants, so this is the largest single recovery lever in the notes. Cost: one exact refit per accepted snap.
*Test*: classic 1% / 5% strict recovery; srbench DEV subset noise 0.01 strict vs clean.
*Cites*: \cite{wallace1987mml,rissanen1983integers,elias1975universal,udrescu2020aifeynman2,barron1998mdl}.

**N3. Integer-relation snapping for constants that are not rationals.**
*What*: PSLQ / LLL find small integer relations among a fitted constant and {1, pi, e, ln 2, sqrt 2, other fitted constants} \cite{ferguson1999pslq,lenstra1982lll,bailey2001parallel}.
A hit is accepted only if its code length beats the float (N2 rule). Relations between two constants of one graph (c1 = 2 c2) remove a parameter.
*Code*: `Model.polish`; `mpmath.pslq` on the fitted value with tolerance = Laplace sd.
*Effect, cost*: at 4-5 digits of precision (what 1% noise gives) PSLQ over 5 basis elements returns false hits; the code-length test must be strict. Expect a small gain over N2 (Planck, Stefan-Boltzmann type constants only).
*Test*: false-snap rate on 200 random floats at the precision of a 1% fit; then classic.
*Cites*: \cite{ferguson1999pslq,lenstra1982lll,bailey2001parallel}.

**N4. Remove redundant parameters before counting them.**
*What*: equality saturation finds an equivalent expression with fewer free constants (a*(b*x) -> c*x), so the penalty d in `lev` is not overpaid \cite{defranca2023overparam,willsey2021egg}.
*Code*: before `fit`; today only exact rank loss is caught (`RANK`), near-redundant constants still cost 0.5 log N each.
*Effect, cost*: de Franca and Kronberger report many GP models over-parameterised; here the grammar is tighter, so the gain may be small. Needs an e-graph library (not in the 500-line budget) or a hand-written rule set.
*Test*: over the cached states of 20 classic runs, the share whose minimal parameter count is below d.
*Cites*: \cite{defranca2023overparam,willsey2021egg,tate2009eqsat}.

## 4. Over-dispersed counts and low SNR: the MAP outscores the truth

**L1. Negative binomial top with the dispersion integrated or profiled.**
*What*: Poisson on over-dispersed counts reads extra variance as signal, so longer formulas win. NB2 (variance mu + mu^2 / k) is the standard fix \cite{lawless1987nb};
which variance law holds (mu^2 or proportional to mu) should be checked, not assumed \cite{verhoef2007quasi}. Shrinking k toward a trend is standard in RNA-seq \cite{love2014deseq2}.
*Code*: `Model.res`, `work`, `lev` get noise = "negbin" (deviance residual at fixed k; k by a 1-D profile inside `fit`, +1 to d). `glm.md` has a negbin in the old pipeline.
*Effect, cost*: should stop the MAP > truth cases on over-dispersed data. Cost: one more scalar per fit; k and the mean trade off at low counts, so expect slower LM. ~15 lines.
*Test*: 20 DEV Poisson draws re-noised as NB (k = 2, 10): truth lev - MAP lev under Poisson vs NB; family chosen.
*Cites*: \cite{lawless1987nb,verhoef2007quasi,love2014deseq2}.

**L2. Dispersion-scaled deviance (quasi-likelihood) as a one-line guard.**
*What*: estimate phi = Pearson chi^2 / (N - d) on a rich model and divide the deviance by it \cite{wedderburn1974quasi}. It is not a likelihood; the justification is a
generalised (loss-based) posterior \cite{bissiri2016general}, and the learning rate can be chosen by SafeBayes under misspecification \cite{grunwald2017safebayes}.
*Code*: `Model.lev`, Poisson branch: `rss / (2 * phi)`.
*Effect, cost*: cheap and blunt. phi estimated from an over-fitted model is biased low, which keeps some over-fitting. Loses the "exact Bayes" claim for counts.
*Test*: same as L1.
*Cites*: \cite{wedderburn1974quasi,bissiri2016general,grunwald2017safebayes}.

**L3. One Tweedie index instead of three families.**
*What*: variance phi mu^p covers Normal (p = 0), Poisson (1), Gamma (2) \cite{jorgensen1987edm}. Choosing p by evidence replaces the domain rule. Densities for
1 < p < 2 need a series \cite{dunn2005tweedie}; extended quasi-likelihood avoids it \cite{nelder1987eql} (DOI UNVERIFIED).
*Effect, cost*: cleaner than a three-way rule, and het1 / het2 data (rule picks LogNormal 31-32 / 45) would get an honest index. Costly density; EQL is again not a likelihood.
*Test*: sweep odd truths, 10 DEV runs per family: chosen p, exact structure.
*Cites*: \cite{jorgensen1987edm,dunn2005tweedie,nelder1987eql}.

**L4. Heteroscedastic and heavy-tailed Normal.**
*What*: the "variance root" model already dropped coverage to 0.58 at N = 2000 (calibration part 2), so do not model the variance with a second graph by default.
Use sandwich intervals (HC3 gave 0.90-0.91) \cite{white1980hc}; a t likelihood for outliers (stress: 6/10) \cite{lange1989robust}; a full mean-and-dispersion model only on request \cite{smyth1989dispersion,rigby2005gamlss}.
*Code*: post-processing of `J` for the sandwich; `Model.res` for t (IRLS weights).
*Test*: stress `hetero` and `outliers`, 5 DEV seeds: coverage, exact support.
*Cites*: \cite{white1980hc,lange1989robust,smyth1989dispersion,rigby2005gamlss}.

**L5. Zero inflation** \cite{lambert1992zip}. Only if real count data show it; adds a second linear predictor. Low priority.

## 5. Extrapolation: ~0 R^2 on real data for every method; v2 has large blow-ups

Be clear about the claim: nothing below makes a wrong formula extrapolate. The reachable goal is no blow-ups and honest intervals outside the box.

**E1. Reject or penalise structures that are undefined or unbounded on a declared wider box.**
*What*: interval arithmetic over the extrapolation box detects poles, ln of non-positive values and overflow \cite{keijzer2003interval}; shape constraints (monotone,
positive, bounded) are checked the same way \cite{kronberger2022shape,bladek2019formal}.
*Code*: a predicate on a `State` before it is reported (or a prior factor in `lprior`); the Lean export already has `assume_holds_on_box` for the train box.
*Effect, cost*: removes blow-ups by construction. Interval bounds are loose for repeated variables, so valid formulas get rejected (dependency problem). ~20 lines.
*Test*: real-data DEV sets: count of test predictions with |error| > 10 sd(y), before / after; extrapolation NRMSE on the 120 TabPFN-comparison runs must not get worse.
*Cites*: \cite{keijzer2003interval,kronberger2022shape,bladek2019formal}.

**E2. Units.**
*What*: with units known, regress on dimensionless groups \cite{buckingham1914pi,bakarji2022pi} or forbid unit-inconsistent nodes during search \cite{tenachi2023physo,udrescu2020aifeynman}.
*Code*: input transform before `Model`, or a mask in `grammar`. Note exp and ln force dimensionless arguments, which prunes EML graphs hard.
*Effect, cost*: lowers p and depth on Feynman-type problems; nothing on data without units. It is side information the competitors in the tables do not get, so report it as a separate row.
*Test*: SRBench Feynman DEV subset with units: solved rate, time.
*Cites*: \cite{buckingham1914pi,bakarji2022pi,tenachi2023physo,udrescu2020aifeynman}.

**E3. Asymptotic prior.**
*What*: constrain or score the leading-order behaviour as inputs grow (polynomial degree, no double exponential) \cite{li2019asymptotic}. Neural nets extrapolate
linearly \cite{xu2021extrapolate}; equation learners were built to do better but only when the form is right \cite{sahoo2018eql,martius2016eql}.
*Code*: a growth-class label per tree computed bottom-up; extra bits for exp-of-growing terms in `bits`.
*Effect, cost*: fewer blow-ups; biases against true exponentials (Arrhenius, decay laws are fine: bounded). A prior change, so it moves every benchmark number.
*Test*: as E1, plus classic recovery must not drop.
*Cites*: \cite{li2019asymptotic,xu2021extrapolate,sahoo2018eql,martius2016eql}.

**E4. Extrapolation-directed evidence.** (ours, builds on \cite{fong2020marginal})
*What*: the log marginal likelihood is an average of leave-p-out scores over all orderings \cite{fong2020marginal}. Order the rows by distance from the box centre and
count only the last 30%: the same evidence machinery, aimed at the edge. Importance weighting toward the test region is the classical alternative \cite{shimodaira2000covariate}.
*Code*: `Model.lev` on two row sets (difference of two evidences); no new fits if done on the top-k states only.
*Effect, cost*: selects among already-found structures; cannot help if none extrapolates. Uses less data for selection, so recovery under noise may drop.
*Test*: 120 TabPFN-comparison runs: extrapolation NRMSE of the pick vs MAP.
*Cites*: \cite{fong2020marginal,shimodaira2000covariate,vehtari2017loo}.

**E5. Report disagreement instead of a point.**
*What*: outside the box, use the spread of the top-k structures' predictions as the interval; stack them on held-out edge rows rather than weight by posterior
mass \cite{yao2018stacking}. Conformal intervals hold in-distribution only \cite{lei2018conformal}; under covariate shift they need density-ratio weights \cite{tibshirani2019shift}.
*Effect, cost*: honest uncertainty, no accuracy gain. infer_rb.md found the mixture predictive loses to the MAP plug-in on classic, so use it for intervals, not means.
*Test*: coverage of 90% intervals on the extrapolation box, classic + real DEV.
*Cites*: \cite{yao2018stacking,lei2018conformal,tibshirani2019shift}.

**E6. Background theory as a filter.**
*What*: accept only formulas derivable from, or consistent with, stated axioms \cite{cornelio2023aidescartes,corywright2024aihilbert}; physical constraints as hard
filters \cite{reinbold2021robust,keren2023framework}.
*Effect, cost*: strong when axioms exist; they rarely do for the real-data sets here. Positioning value more than benchmark value.
*Cites*: \cite{cornelio2023aidescartes,corywright2024aihilbert,reinbold2021robust,keren2023framework}.

## 6. Structure-mass calibration

**C1. Merge equivalent graphs with an e-graph instead of numerical fingerprints.**
*What*: merging forms of one structure was the largest calibration gain (Brier 0.150 -> 0.120). Equality saturation with a rule set computes the equivalence classes
symbolically \cite{willsey2021egg,tate2009eqsat}; it is used to explore and dedup SR model sets \cite{defranca2025reggression,defranca2025eggp}.
*Code*: `canon`, `fkey`, the `mass_fam` post-processing; rules = the Lean-proved R1-R8, so every merge has a proof (V3).
*Effect, cost*: fixes merges that `fkey` misses (equal only off the sampled rows, or equal up to more than a + b f). Equivalence of elementary expressions is undecidable in
general \cite{richardson1968undecidable}, so the merge is a lower bound on the class. External dependency or ~60 lines of rewrite code.
*Test*: classic 240 cached runs: Brier / ECE of merged mass, e-graph vs numeric.
*Cites*: \cite{willsey2021egg,tate2009eqsat,defranca2025reggression,defranca2025eggp,richardson1968undecidable}.

**C2. Estimate the mass of structures never scored.** (ours, builds on \cite{clyde2011bas})
*What*: `mass` normalises over scored states, so a missed truth has mass 0 and the top bin is over-confident. The Good-Turing estimate of unseen mass is the share of
visits to states seen once \cite{good1953population} (DOI UNVERIFIED); sampling without replacement with a bound on the remainder is the model-space version \cite{clyde2011bas}.
*Code*: post-processing of the chain's visit counts (not the cache).
*Effect, cost*: a scalar deflation of all masses; fixes the top bin if chains mix locally. Good-Turing assumes independent draws; MCMC draws are not, so thin first. ~5 lines.
*Test*: classic 240: reported -> recovered per bin, with ZS (the 0.99 -> 0.93 bin).
*Cites*: \cite{good1953population,clyde2011bas}.

**C3. Simulation-based calibration on prior draws.**
*What*: draw (graph, constants, data) from the model's own prior, fit, and check that the rank of the truth's mass and of each constant is uniform \cite{talts2018sbc}.
It tests prior, evidence and sampler together; `prior_data.py` (neural-init) already samples the prior.
*Effect, cost*: diagnostic only. Separates "search bias" from "evidence bias" by depth stratum. 200 draws x 30 s.
*Cites*: \cite{talts2018sbc,gneiting2007scoring}.

**C4. Median-probability reporting.**
*What*: report roots with inclusion probability > 0.5 and SuSiE-style credible sets instead of the single MAP \cite{barbieri2004median,wang2020susie}; `rb.py` already
gives low-variance inclusion probabilities.
*Effect, cost*: better-calibrated statements at no cost; the median model need not be a valid graph when roots interact, so it is a report, not a predictor.
*Test*: linreg and classic: calibration of inclusion probabilities.
*Cites*: \cite{barbieri2004median,wang2020susie,hoeting1999bma,raftery1997bma}.

**C5. One scalar temperature, fitted on DEV.**
*What*: post-hoc temperature scaling of log masses \cite{guo2017calibration}; quantile recalibration for predictive intervals \cite{kuleshov2018calibrated}; or the
SafeBayes learning rate inside the model \cite{grunwald2017safebayes}.
*Effect, cost*: fixes ECE, hides the cause. The notes deliberately used no post-hoc recalibration; if used, say so, and fit on DEV only.
*Cites*: \cite{guo2017calibration,kuleshov2018calibrated,grunwald2017safebayes}.

**C6. Multiplicity-adjusted prior on the number of roots.**
*What*: the prior on K is geometric (2^-(K+1)) whatever the pool size. A beta-binomial prior adapts to the number of candidates \cite{scott2010multiplicity}; priors on
dimension with exponential decay give the right contraction rates in sparse regression \cite{castillo2015sparse}.
*Code*: `Model.lprior`.
*Effect, cost*: matters at p = 500 and in the dense stress case (0/10 for all methods). Must stay a Kraft-normalised code to keep the theory claim.
*Test*: linreg false positives (0.07 today) and exact support; stress `dense`.
*Cites*: \cite{scott2010multiplicity,castillo2015sparse,madigan1994occam}.

## 7. Amortised and neural-guided search: why ours gave nothing, and what is left

**Why it failed.** Pretrained set-to-equation models \cite{biggio2021nesymres,kamienny2022e2e,valipour2021symbolicgpt,lample2020symbolic} pay off when search is the
bottleneck and the test problems come from the training prior. On the mini-set only 2 of 38 cases were search misses, so there was no room; and at depth >= 3, where
there is room, the net's top-40 held the true root as rarely as v2's own pool (0.35). The net learned the easy part of the prior.

**A1. Use the heads, not the tree decoder.** (ours, builds on \cite{muller2022pfn})
*What*: the exp-top head was 0.90-0.92 accurate. Use it (and a noise-family head) to choose the starting top per chain, in the spirit of amortised posterior
approximation \cite{muller2022pfn,hollmann2025tabpfn}.
*Code*: `fast(...)` initialisation only; proposals and scores unchanged.
*Effect, cost*: addresses "exp top never flips in fast phase 1" for the price of a numpy forward pass. D3's "one phase 1 per top" does the same without a net; compare both.
*Test*: the 3 lost Poisson runs + mini-set.
*Cites*: \cite{muller2022pfn,hollmann2025tabpfn,biggio2021nesymres}.

**A2. Train where search fails.**
*What*: retrain with depth 3-4 over-sampled and inputs p > 12, and decode with the fit in the loop (beam on exact scores, as `seed` did) \cite{kamienny2022e2e,shojaee2023tpsr,bendinelli2023controllable}.
*Effect, cost*: uncertain; 1,000 shapes cover 88% of roots overall but far less at depth 4. Hours of training. Only worth it after D4-D6 show what is still missed.
*Test*: prior depth >= 3 stratum, 40 cases, 60 s.
*Cites*: \cite{kamienny2022e2e,shojaee2023tpsr,bendinelli2023controllable,holt2023dgsr}.

**A3. Per-problem policy gradient.**
*What*: deep symbolic regression trains a sequence policy on each dataset with a risk-seeking objective \cite{petersen2021dsr,landajuela2022udsr}.
*Effect, cost*: thousands of exact fits per problem, against a method whose bottleneck is exact fits. Not recommended.
*Cites*: \cite{petersen2021dsr,landajuela2022udsr,mundhenk2021seeding}.

**A4. GFlowNet as a learned global proposal.**
*What*: a GFlowNet learns to build objects with probability proportional to a reward \cite{bengio2021flow,bengio2023foundations}, trained by trajectory
balance \cite{malkin2022tb}; it has been used for posteriors over DAGs \cite{deleu2022daggfn} and for symbolic regression \cite{li2023gfnsr}; a related entropic-RL sampler targets a Bayesian posterior over expressions \cite{boussif2026bayesian}.
Here: trajectory = add root / grow node; reward = exp(beta lp) from the cache (free off-policy data); use the trained sampler as an independence proposal inside MH, so
the posterior stays exact.
*Code*: new file; `Chain.mh` takes its log q.
*Effect, cost*: rewards differ by hundreds of nats, so training needs strong tempering and the proposal will rarely be accepted at beta = 1. Per-dataset training costs minutes.
Lower expected gain / cost than D4-D6.
*Test*: 5 gap problems: acceptance rate of the independence move; recovered count.
*Cites*: \cite{bengio2021flow,bengio2023foundations,malkin2022tb,deleu2022daggfn,li2023gfnsr,boussif2026bayesian}.

**A5. LLM proposals.**
*What*: an LLM proposes equation skeletons from variable names and context \cite{shojaee2024llmsr,romeraparedes2024funsearch}; they enter the pool only.
*Effect, cost*: Feynman-type benchmarks are in the training data of any LLM, so benchmark gains would be recall, not discovery. Never on the holdout. Only for named real-data problems.
*Cites*: \cite{shojaee2024llmsr,romeraparedes2024funsearch}.

## 8. Headline claims: parsimony, probabilistic, universal, verified

**P1. State what the code-length prior buys, with the right theorem.**
*What*: for a countable model class and a prior 2^-bits, the Bayes / two-part-code estimator has risk bounded by the index of resolvability: min over G of
[bits(G) / N + approximation error of G] \cite{barron1991minimum}. With EML universal approximation \cite{germany2026universal} this gives consistency for truths
outside the class and a rate for truths inside it. That is the precise form of "bounded Solomonoff regression"; it is not Solomonoff dominance.
*Effect, cost*: text only. Replaces a loose claim with a cited bound.
*Cites*: \cite{barron1991minimum,germany2026universal,barron1998mdl,grunwald2007mdl,vitanyi2000mdl}.

**P2. Learn the operator code from a corpus.**
*What*: BMS takes its prior from equation corpora \cite{guimera2020bms}; n-gram operator priors improve exhaustive SR \cite{bartlett2023priors}. Fit the `BITS` table
(and a bigram version) to a corpus, renormalise to keep Kraft.
*Effect, cost*: likely recovery gain on physics laws. It is tuning the prior to the benchmark family: report alongside the fixed code, and never fit on VAL / holdout equations.
*Test*: fit on an outside corpus; classic DEV recovery and prior-draw recovery (which must drop: the code no longer matches the generator).
*Cites*: \cite{guimera2020bms,bartlett2023priors,hansen2001mdl}.

**T1. Tie the budget schedule to Levin search.** (ours, builds on \cite{levin1973universal} and \cite{schmidhuber2002speed})
*What*: Levin's universal search gives programs time in proportion to 2^-length \cite{levin1973universal}; the Speed Prior and OOPS turn this into a prior and an
incremental solver \cite{schmidhuber2002speed,schmidhuber2004oops}, with loss bounds in \cite{filan2016speed}. The fast path's adaptive depth is the same shape.
Make it explicit: phase k may spend 2^k time units on states of at most k bits.
*Code*: `fast(...)` schedule and the early-stop rule.
*Effect, cost*: a time bound of order 2^bits(G*) x fit time to state in the paper, and a principled stop rule. Performance effect unknown; the current schedule was tuned.
*Test*: DEV: regress log time-to-MAP on bits(MAP) (depth 0-4 medians are 0, 10, 42, 98 s); a slope near 1 bit per doubling supports the claim.
*Cites*: \cite{levin1973universal,schmidhuber2002speed,schmidhuber2004oops,filan2016speed,hutter2005uai}.

**T2. Say exactly where universality stops.**
*What*: Solomonoff's prior is over all programs of a universal machine \cite{solomonoff1964a,solomonoff1964b} with convergence bounds in \cite{solomonoff1978complexity}; it is incomputable.
Ours is a computable prefix code \cite{chaitin1975theory} over a class that is not Turing-complete at fixed depth. Closed-form analytic maps reach Turing power only
under iteration \cite{koiran1999closed}, as do recurrent nets with rational weights \cite{siegelmann1995computational}. So the honest universality route is the
iterated / ODE extension (`pde_ode.py`), not deeper static graphs. EML constants are the EL numbers, a strict subset of closed forms \cite{carney2026inexpressibility,chow1999closed}.
*Effect, cost*: text; prevents an over-claim a referee would catch.
*Cites*: \cite{solomonoff1964a,solomonoff1964b,solomonoff1978complexity,chaitin1975theory,koiran1999closed,siegelmann1995computational,li2019kolmogorov,hutter2007universal,rathmanner2011philosophical}.

**T3. Why a simplicity prior at all.**
*What*: without a bias no learner beats another on average \cite{wolpert1997nfl}; a universal simplicity prior is the bias that escapes this in the sense of \cite{lattimore2013nfl};
random programs produce simple outputs exponentially more often \cite{dingle2018simplicity}. Use these three for the motivation paragraph.
*Cites*: \cite{wolpert1997nfl,lattimore2013nfl,dingle2018simplicity}.

**T4. Explicit vs amortised universal priors.** (ours, builds on \cite{muller2022pfn})
*What*: transformers trained on draws from a prior approximate its posterior predictive \cite{muller2022pfn}; TabPFN does this for a causal-model prior \cite{hollmann2025tabpfn},
and \cite{graumoya2024universal} for data from a universal machine. Ours computes the posterior under an explicit code and returns the program. Cross-prior
experiment: v2 on TabPFN-style prior draws and TabPFN on EML-prior draws, in-distribution and extrapolation.
*Effect, cost*: a clean figure for the positioning; 2 x 100 DEV fits.
*Cites*: \cite{muller2022pfn,hollmann2025tabpfn,graumoya2024universal}.

**V1. Certificates for the fit, not only the formula.**
*What*: per-fit Lean check that the reported coefficients satisfy the normal equations on rational data (future_work item) \cite{demoura2021lean4,mathlib2020}.
*Effect, cost*: closes the gap "equation certified, numbers not". Rational arithmetic on N = 1000 rows is slow in the kernel; do it for the reported MAP only.
*Cites*: \cite{demoura2021lean4,mathlib2020}.

**V2. Certified domain on a box.** E1 with the interval bound proved in Lean instead of computed in floats: turns `assume_holds_on_box` into a theorem for the declared box.
*Cites*: \cite{demoura2021lean4,keijzer2003interval,bladek2019formal}.

**V3. Proved rewrite rules feed the e-graph.** (ours, builds on \cite{willsey2021egg}) Rules with division and ln are unsound without side conditions; using only Lean-proved R1-R8 in C1 / N4 makes every merge a theorem.
*Cites*: \cite{willsey2021egg,mathlib2020,richardson1968undecidable}.

**V4. Positioning against derivability checks.** AI Descartes and AI Hilbert verify a formula against background axioms \cite{cornelio2023aidescartes,corywright2024aihilbert};
this project verifies that the reported object is the fitted graph and lies in the class. Different guarantees; say so.

---

## 9. Ranked shortlist: expected gain / cost

Ranking is judgment from the notes, not measurement. "Gain" is on the weakness named.

| # | idea | weakness | expected gain | cost | runner |
|---|---|---|---|---|---|
| 1 | N2 precision-priced constants + rational snapping by code length | noise: SRBench 1% strict 0.148 vs BMS 0.315 | high | ~20 lines in `polish`, CF/CR | noise |
| 2 | D5 sparse-regression start for p > 12 (both tops) | search: `p500_n50` LogNormal 0/8, 36-nat miss | high on wide cells | ~15 lines in `greedy` | search |
| 3 | S1 delayed acceptance on fast scores | time: 60% in exact LM | ~30-40% time | ~10 lines in `Chain.mh` | speed |
| 4 | N1 closed-form mixture of g (robust / hyper-g/n; EB-g as baseline) | noise: flat evidence < 4% | medium; needs C2 | ~5 lines in `lev` | noise |
| 5 | D3 top-flip with matched roots (or one phase 1 per top; A1 head) | search: exp top never flips | medium (Poisson 18/48) | ~15 lines in `wrap` / `fast` | search |
| 6 | L1 negative binomial top | counts: MAP > truth | medium on over-dispersed data | ~15 lines in `res` / `work` / `lev` | noise |
| 7 | C2 unseen-mass (Good-Turing) deflation + C1 merge | calibration: top bin 0.99 -> 0.93 | medium | ~5 lines post-processing (+ e-graph later) | graph-v2 |
| 8 | S2 raced LM chunks in pool builds, + S3 exact Jacobian | time | 1.3-2x on builds | ~30 lines | speed |
| 9 | E1 interval-arithmetic domain filter on the declared box | extrapolation blow-ups | removes blow-ups, no R^2 gain | ~20 lines, post-fit | graph-v2 |
| 10 | D4c 2-step neighbourhood into the pool (shotgun on fast scores) | search: Coulomb, depth 3 | low-medium (gap 4/9) | ~15 lines in `block` tables | search |

Next five, not ranked: D2 (SMC), D6 (separability pre-pass), T1 (Levin schedule), C3 (SBC diagnostic), P1/T2 (theory text; no code, should be done regardless).
Not recommended now: A3, A4, A5, S4, L3, E6.

## 10. Dropped ideas and citations

- No idea was dropped for lack of a verified citation: `python notes/check_ideas.py` asserts that every idea block has at least one key whose entry has a DOI or arXiv id and no UNVERIFIED field.
- Ideas marked "(ours, builds on ...)" have no direct source; the key is the closest prior work.
- Citations dropped: arXiv 2512.10849 (from literature.md; not identifiable); TRANSIT (PLDI 2013), considered for D9, because sources disagree on its DOI.
