# A true posterior and a real sampler: plan (26 December, before any marked run)

**Two faults in the direction "same target, better sampler".**
- Today's target is not a full Bayesian model for the exp output and for free constants: the intercept has a flat prior, constants have no prior (only 1/2 log N), the exp output borrows the linear formula. One cannot draw a truth from it, so calibration can't be tested. **The target must change there.** For linear output without free constants only the intercept and the normalisation change.
- No sampler can promise to find a lone good equation in 2^40 candidates. A guarantee is possible only on the part that is scanned completely; beyond it we can test, not prove.

## Model (normal noise first; lognormal with exp output is the same on ln y; Poisson not planned)
- Space: fewer than N / 2 roots (a limit that must never bind: shown in stage 3), each a canonical tree of at most 40 bits (more only if today's prior allows a cheaper form), one tree per class a + b t. exp output only with a root. Prior as today, 2^-bits, restricted to this space.
- In the prior: finite on the box at its constants, column below 1e12, intercept in or out (1/2 each).
- sigma: 1/sigma. Intercept: N(0, t^2 sigma^2), t = 1, 10, 100, 1000 with 1/4 each. Coefficients: g-prior, g = N, on centred columns (not centred without intercept). exp output: m = exp(a) has the half-normal of the same mixture, coefficients the g-prior of the linearised model, sd ~ sigma / m.
- Free constants: Cauchy(0, 5), in units of the range (c * t) or size (c + t) of their subtree. Everything is proper but sigma, and sigma is a pure scale: calibration at sigma = 1 is exact.
- Evidence: closed form, or, for constants and the exp output, importance sampling around the Laplace fits plus 10% prior draws. Its error is measured for every graph; Laplace alone is never the answer.

## Sampler
1. **Scanned layer**: all trees up to B bits as columns (B as large as 100,000 columns allow). By count, trees up to 24 bits (57,000 to 79,000, 2 to 50 inputs) hold 86-91% of the prior mass per root up to 40 bits (rationals and pointers left out of the count).
2. Every step scores ALL additions, deletions and swaps in this layer, picks one by a locally balanced weight (Zanella) and corrects by Metropolis; two temperatures; pair moves as now.
3. Deeper roots: today's `deep` and `wrap` moves and prior draws, all with their reverse probability.
4. **What search found** is a finite set C with a known sum: an independence proposal from C (density exp(lp) / Z_C). It does not change the target. Each return to C starts afresh, which gives honest errors.
5. Output: probabilities with an error, the mass outside C, and "not certified" if the checks below fail.

**Why it can mix where the others failed.** Missing mass was .57 because it is spread over thousands of small graphs. Metropolis and SMC had to VISIT them; here each step SUMS them (Rao-Blackwell). SMC started from the prior, far from the answer; here chains start at C and at the empty graph, and their disagreement is the alarm. No theorem covers our strongly correlated columns.
**Cost (measured, one thread).** One scan of 100,000 columns x 200 rows: 6 ms, 15 ms against 5 roots. 200 x 50: about 1,500 steps in 40 s. **Risk:** search alone took 8, 35 and 110 s (its limit) on three such sets; it must be cut to 60 s, which may cost right terms.

## Marks (one attempt each; stop at the first stage that fails)
| stage | mark |
|---|---|
| 1 evidence | 200 graphs against quadrature: error at most .05 nats for 95%, .2 for all |
| 1 enumerated | weak, present, exp output, and 10 inputs with exp(x1 - x2^2); 8 runs each, scored by a separate program from the definition: total variation at most .03 (pooled), 12 best within 7.3 errors, mass outside C within .05 |
| 2 calibration | truths from the prior with at least 1 root: 300 sets (2 and 10 inputs), 60 sets (50 inputs); again with g = 100 N in both truth and fit (sharp, separate modes). Rank of the truth uniform (KS p > .01 in each of the 4 groups); stated probability of the best equation minus its hit rate at most .05 or 2.6 errors |
| 2 missed mode | the truth IS an exact draw from the posterior. The sampler is not told it. Share of truths never scored at most the stated unseen mass + 2.6 errors. Power: with the truth's mode hidden from the sampler in 20% of the sets the test must fail |
| 3 chains | 2 from C, 2 from empty, on open data: certified = R-hat of lp at most 1.05 and inclusion probabilities within .1. At least 80% certified (up to 10 inputs), 50% (more). Of 40 certified sets, a run 10 times longer finds a new graph with share above .05 in at most 2 |
| 3 time | 200 x 50, 10 sets: at most 120 s each, search included |
| 3 answers | every fifth of the 560 open sets (112), against final-v3-fix with the same 120 s: right terms at most 2 sets fewer, median ratio of squared errors at most 1.02; mean of the squared errors capped at 1 at most .01 worse, paired |

If stage 1 or 2 fails, the answer to the owner is no, with the numbers. If only "certified" fails, the result is a true posterior for small problems and a warning for the rest.

**Changed on 26 December after the coordinator's answer, before any run:** no limit of 8 roots; the mean capped error is a mark, because our known fault is a few very large misses. Also:
- Part A (notes/theory.md) comes first. Every change of the target is measured by itself with the search unchanged; the plainest prior that does the job wins, and if importance sampling hardly moves the answers, Laplace stays, called an approximation, with its error.
- The largest N and p for which a posterior is claimed are stated with the results. Beyond them the output is "share among the equations found".
- If a search cut to 60 s costs right terms, the search keeps the full time and the sampler is an option of its own.
- Stage 1 may run; stages 2 and 3 only after the coordinator's word.

# The true sampler, as built (sampler.py, sampler_free.py)
Metropolis-Hastings; the target is the exact posterior of reference.py, prior x evidence. One step in ten draws a fresh equation from the prior and takes it with probability min(1, evidence ratio). The other steps add, delete or swap a term or flip the exp output, each corrected by the ratio of the ways forth and back.
**It converges, provably.** Each step leaves the posterior unchanged (checked for every pair of equations). A jump reaches equation G with probability at least (Z / Lmax) times its posterior, so after n steps the distance is at most (1 - Z / (10 Lmax))^n. Distance = total variation: the largest error in the probability of any statement about the equation.

**Case 3 (12,883 equations; the case where the fast answer names the wrong equation).** Second column: computed from the transition probabilities, no simulation. Plot-ready: results/true_sampler/sampler_3.csv.
| steps | distance of the chain's distribution | proved: at most | 8 chains, distance of the visited shares |
|---|---|---|---|
| 1 | 1.00 | 1.00 | 1.00 |
| 100 | .80 | 1.00 | 1.00 |
| 1,000 | .29 | 1.00 | .59 |
| 3,162 | .034 | .99 | .23 |
| 10,000 | .0002 | .97 | .13 |
| 100,000 | - | .75 | .026 |

- The chain gets there much faster than the proof promises. The proof uses jumps only; the local steps do most of the work.
- Two different errors. After 10,000 steps WHERE the chain is has the right distribution; the visited SHARES still carry the noise of a finite, correlated sample and need 100,000 steps and 8 chains.
- The proof needs the largest evidence Lmax, known here from the list. For linear output a bound is known in advance, (1 + N)^((N - 1) / 2): the guarantee per step is then 1e-92 in case 5, true and useless. **With exp output that bound does not hold** (in case 4 the evidence is above it), so without a list the chain still converges, but no speed is proved.

**All eight cases**, mark: total variation of 8 chains x 100,000 steps, first tenth dropped, at most .03:
| case | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 8 chains together | .002 | .019 | .024 | .004 | .016 | .022 | **.057 FAILED** | .007 |
| worst single chain | .011 | .084 | .18 | .040 | .069 | .085 | .26 | .036 |
| distribution of the chain after 10,000 steps, exact | 0 | 5e-9 | 2e-4 | .091 | 3e-6 | 7e-10 | .006 | 0 |

Case 7: the chain is where it should be, but it stays long at sin(c x), so its shares need more than 800,000 steps. Case 4 is the slowest to find its answer: ten inputs, and one equation holds .97.

**Without the list (sampler_free.py)**: every written equation up to 40 bits and 3 terms, cases 1-3. A function gets the sum over all its written forms, there are no pointers; so its prior is close to the package's, not equal.
- Self-test on a small space, all 405 forms listed: distance .004; the machine draws its own prior: .003.
- First against second half of 8 chains: case 1 .009 (100,000 steps), case 2 .022 (500,000), **case 3 .099 (500,000): not converged, no claim.** Its order of equations agrees with the reference (exp: x2^2 + x1 first, .38; exp: x1 + x2 second, .25).
- Two-sided bounds on log Z on 40 data sets drawn from the model, linear output: mean gap .01 nats, largest .21 (3,000 steps). Only 9 of the 40 truths had a term, so this is mostly an easy test.

**What this means.** The posterior of the theory can be sampled correctly on small problems, and the sampler names the right best equation where the fast answer does not (case 3). It is not a replacement: 100,000 steps for 2 inputs and 30 rows, against 15 to 30 seconds of the fast search on much larger problems.
