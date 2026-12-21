# Deep search: the classic equations nobody recovers

Branch `deep-search` (starts from graph-v2, `origin/graph-v2` 11f35fc merged in). Code: `deep_moves.py` only; `graph_eml.py` is untouched.
Data: `bench_classic.py` truths, N = 300, noise 1 % / 5 % of rms f, seeds 0-2 (6 runs per target), Normal noise.
Recovered = the MAP structure (max over every scored structure), constants refit to the noiseless target, matches to 1e-6 (bench_unified.check).

## 1. Score problem or search problem?

For each target the true structure is built as a v2 state (several algebraic forms, best one kept) and its exact log posterior is compared
with the MAP the sampler finds (`python deep_moves.py diag`). "search" = truth scores higher but was not found; "score" = the MAP scores higher.

| target | v2, 40 sweeps | verdict (6 runs) | truth − MAP (nats) | cause |
|---|---|---|---|---|
| relativistic m0/√(1−v²/c²) | 0/6 | 4-5 search, 1-2 score | 1 %: +3 … +5; 5 %: +1.2, −2.2, −5.3 | search: needs `1 − (v/c)²` under a √ in a denominator; no move builds `u(1 − ·)`, and `1 − g` alone is banned as a root (affine copy of `g`). Score at 5 % (seeds 1, 2): `m0·exp(b (v/c)³)` fits within the noise and is 7 bits cheaper. |
| Planck ν³/(e^{ν/T} − 1) | 0/6 | 5 search, 1 score | +2.2 (1 %), +0.07 … +0.95 and −0.8 (5 %) | search with a barrier: the MAP is the Wien-type `exp(a + b ν/T + c ln ν + d ln T)`. The truth needs `ln(e^{ν/T} − 1)` (3 nodes around ν/T) and then makes `ln T` redundant; the state in between (better context, redundant root still there) is 8 nats below the MAP, the log form without it 0.3 below, only the product form `ν³/(e^{ν/T} − 1)` is above (+2.2). |
| competitive inhibition | 0/6 | 6 search | +8 … +30 | search: junk roots + a 2-constant denominator. Cheapest exact form is `(c + (c' + I)/S)^-1`. |
| Bateman 5(e^{−0.2t} − e^{−1.5t}) | 0/6 | 6 score | −2.7 … −7.1 | score: `exp(a + b cos(ln t) + c ln t + d t)` (1 %) and `exp(a + b ln t + c √t)` (5 %) fit within the noise with 3 linear coefficients; the truth needs 2 rates inside exp (2 bits + ½ ln N each) and is 4-6 bits longer. Also a search hole: two copies of `exp(c t)` reached with default constants start at the same c and are scored −inf (first fit is cached). |
| Haldane 2S/(0.5 + S + S²/3) | 0/6 | 6 score | −0.4 … −7.8 | score: `S^b (c + S)^d` (1 %) or `sin(c + ln S)`, `S/(c + S)²` (5 %) fit within the noise; the rational denominator with 2 constants costs ~10 bits more than two log roots. |
| damped e^{−0.3t} cos 2t | 6/6 | recovered | 0 … −0.8 | none (the −0.8 is `cos(t + t)` vs `cos(2t)`: same function). |
| distance √(x² + y²) | 6/6 | recovered | +0.7 | none; v2 returns `exp(½ ln(x² + y²))`, the deep moves return `sqrt(add(sq x, sq y))` (0.7 nats better). |

Score problems are not fixable inside the same posterior at N = 300: the prior prefers a sum of cheap roots under the exp top to one deeper root
with inner constants, and the data cannot tell them apart. Refitting the same two structures on more data (same noise), truth − (N = 300 MAP) in nats:

| target, noise (score runs) | N = 300 | 1000 | 3000 | 10000 |
|---|---|---|---|---|
| Bateman 1 % (3 runs, median) | −2.8 | +5.5 | +49 | +289 |
| Bateman 5 % (3) | −5.2 | +2.1 | +41 | +131 |
| Haldane 1 % (3) | −2.6 | +7.4 | +40 | +139 |
| Haldane 5 % (3) | −6.8 | −1.8 | +6.0 | +22 |
| relativistic 5 % (2) | −3.7 | +8.7 | +50 | +126 |
| Planck 5 % (1) | −0.8 | +0.6 | +8.5 | +41 |

(results/deep_mix_15_15_10_s120.jsonl, field `truth_minus_map_at_N`; the approximant is fixed at the N = 300 MAP, so this is an upper bound on the gap.)

So the truth overtakes these approximants by N = 1000 at 1 % noise and by N = 1000-3000 at 5 %. What would move the crossover to N = 300 is a
prior change (graph-v2's to decide, not done here): the Kraft charge LZ = 1.94 bits per symbol makes a 9-symbol rational 6 bits dearer than a
6-symbol log form, and every root under the exp top gets a free coefficient for ½ ln N while a constant inside a tree pays 2 bits + ½ ln N.
BMS / SINDy-PI get Bateman / Haldane because their hypothesis classes do not contain these approximants, not because they score them better.

## 2. Moves (all inside the same posterior)

`G.run(X, y, noise, mv=deep_moves.MOVES)` adds three kernels to v2's sampler. The target is graph_eml's exact log posterior; fast scores
(v2's working-response evidence on ≤ 100 data rows) only shape proposals.

- **deep** — informed neighbourhood move on one root. Labels of a state: (swap) the top ≤ 3 levels of any subtree replaced by a context around
  one of its sub-subtrees `s`, or by `s` itself (wrap, unwrap, change a wrapper); (add) a new root = a leaf, a context around a leaf, or a clone
  of a root with free constants at another grid constant (sum of exponentials); (delete) any root. Contexts: `u(s)`, `u(a(s))`, `u(a(u'(s)))`, `a(s)`
  with u, u' unary and a ∈ {+1, −1, 1 − ·}; `c + s`, `u(c + s)`, `exp / sin / cos(c·s)` with c from a 1-D grid scan (best grid value = LM start);
  `s op x_j`, `x_j op s`; `s + c·t` for a shallow t (a rational denominator grows one term at a time). ~7-15 k labels per state, scored in batches
  (0.05-0.15 s). A label is drawn ∝ √(fast posterior ratio) (locally balanced); the MH ratio uses the summed probability of every label that
  builds the proposed state, forward and reverse (duplicates after canonical sorting are counted).
- **deep2** — two labels, one accept: the first greedy on the fit (swaps do not pay for size), the second by the usual weights, e.g. "wrap ν/T
  in ln(e^· − 1)" then "delete the ln T root it made redundant". A product-form state may first be opened into its log form and a log-form result
  closed into its product form (prob ½ each). The reverse proposal is the same path backwards, so detailed balance holds path by path.
- **factor** — `exp(a + Σ b_k ln A_k)` with every b_k within 0.15 of ±{½, 1, 2, 3} ↔ `a + b Π A_k^{p_k}` (one product root, no free exponents):
  a deterministic pairing of states, proposed only when it maps back, ratio 1. It removes K − 1 coefficients (½ ln N each).

Detailed balance (`python deep_moves.py dbcheck`, results/deep_dbcheck.jsonl): tiny space (p = 1, N = 40, unaries {exp, ln}, ≤ 3 nodes per root,
≤ 2 roots), closed under the moves by enumeration: 149 and 177 states on two data sets. (i) the summed label probabilities equal the proposal's
actual distribution over states (1813 / 2398 state pairs, both weightings); (ii) the exact transition matrix of deep + deep2 + factor satisfies
π(x)P(x,y) = π(y)P(y,x) and πP = π to 1e-16; (iii) a 400 000-step run of the real kernels: transition counts out of every state visited ≥ 1000
times are within 2.6 standard errors of the matrix (97 cells with ≥ 5 expected counts, rare cells pooled per row within 2.1). Visit frequencies
match π to 0.003 on data set 0 and 0.03 on data set 1 (a state behind a rarely accepted pair mixes slowly: 0.032 mass, 0.014 visits).

## 3. Recovery before / after

Recoveries out of 6 on the hard targets (merged v2 11f35fc; secs = mean wall time per run, 4 runs in parallel on 4 cores).

| target | v2, 40 sweeps | v2, 400 sweeps | + deep (.15, .15, .10), 120 sweeps | + deep (.04, .04, .04), 300 | + deep (.05, .12, .05), 200 |
|---|---|---|---|---|---|
| relativistic | 0 (16 s) | 0 (57 s) | 3 (73 s) | 4 (87 s) | 4 (118 s) |
| Planck | 0 (15 s) | 0 (73 s) | 3 (86 s) | 1 (101 s) | 2 (148 s) |
| competitive inhibition | 0 (12 s) | **5 (48 s)** | 2 (90 s) | 5 (95 s) | 4 (127 s) |
| Bateman | 0 (6 s) | 0 (33 s) | 0 (35 s) | – | – |
| Haldane | 0 (5 s) | 0 (32 s) | 0 (43 s) | – | – |
| damped | 6 (7 s) | 6 (30 s) | 6 (41 s) | – | – |
| distance | 6 (11 s) | 6 (30 s) | 6 (41 s) | – | – |

Files: results/deep_diag.jsonl, deep_diag_long.jsonl, deep_mix_*.jsonl. The mix in brackets is the share of (deep, deep2, factor) next to v2's moves.

- relativistic: 0 → 3-4 of 6 comes from the deep moves (v2 alone stays at 0 with 10x the sweeps). The 2 misses are the 5 % score runs, so 4/6 is the ceiling.
- Planck: 0 → 1-3 of 6, not stable across mixes. 1 run is a score problem; in 2 runs (1 %, seeds 1, 2) the chains never reach the Wien-type state (v2 issue below).
- competitive inhibition: **not** a deep-move result. graph-v2's own `inv(c + G)` wrapper and constant-wrap moves recover it 5/6 once given 400 sweeps; with the deep moves it is 2-5 of 6 at similar wall time. (An earlier message to the coordinator credited the deep moves; that was wrong.)
- Bateman, Haldane: 0/6 either way (score problems). damped, distance: 6/6 either way.
- Cost: a deep table is 0.05-0.15 s, so a run with the deep moves costs about as much as v2 with 3-4x the sweeps.

## 4. Full classic suite (regression check)

Incomplete. v2's own moves at 400 sweeps on all 40 targets: 200 of 240 runs done when the run was stopped (seeds 0, 1 at both noise levels and seed 2 at 1 %;
results/deep_classic_v2_s400.jsonl): 176/200 recovered, mean 47 s per run. Misses: relativistic 0/5, Planck 0/5, Haldane 0/5, Bateman 0/5, logistic 3/5,
Hill n=3 4/5, competitive 4/5; the other 33 targets 5/5.
The same suite **with the deep moves has not been run**, so "no regression on the full classic suite" is not shown yet. Only the 7 hard targets were run with them.

## 5. Verdict

- Search problems the deep moves fix: relativistic (to its ceiling of 4/6) and, unreliably, Planck (1-3 of 6).
- Search problem v2 already fixes with more sweeps: competitive inhibition (5/6).
- Score problems, not fixable at N = 300 inside this posterior: Bateman, Haldane (0/6), plus relativistic and Planck at 5 % in 3 runs. Baselines still win there
  (Operon / BMS on Bateman, SINDy-PI on Haldane).
- The moves are exact (dbcheck) but expensive, and results vary with the move mix and budget: the chains are not converged at these budgets.

## Status / next / commands (paused on the coordinator's request; background runs killed)

Done: diagnosis, moves, dbcheck, hard-target runs at three mixes, v2 baselines at 40 and 400 sweeps, 200/240 of the full-suite v2 baseline.
Next, in order:
1. Finish the full classic baseline (the last 40 runs: seed 2 at 5 %), then run the full suite with the deep moves and compare target by target:
   `SWEEPS=400 NPROC=4 python deep_moves.py diag all > results/deep_classic_v2_s400.jsonl` (reruns all 240, ~60 min)
   `SWEEPS=120 NPROC=4 python deep_moves.py bench all > results/deep_classic_deep_s120.jsonl` (~45-60 min; default mix .04, .08, .04 is untested as such)
2. Fast path (coordinator's request): recovery vs wall time at 40 / 80 / 120 sweeps on the 7 hard targets, with and without the deep moves:
   `for S in 40 80 120; do SWEEPS=$S python deep_moves.py bench > results/deep_bench_s$S.jsonl; SWEEPS=$S python deep_moves.py diag > results/deep_diag_s$S.jsonl; done`
3. Fill sections 3-4 with those numbers and message the coordinator (`@parent`).
Other commands: `python deep_moves.py dbcheck` (2 min); `DEEPW=deep,deep2,factor` sets the mix; `NPROC` the processes.
Ideas not tried: a move that changes `top` together with the roots (Planck seeds 1, 2), multi-start in `state()`, cheaper tables (fewer contexts per node).

## Notes for graph-v2

- Merge: `deep_moves.py` is self-contained (`Model.deep / deep2 / factor` are attached on import; `MOVES` = v2's + deep .04, deep2 .08, factor .04).
- `state()` caches the first fit of a structure. Two copies of a free-constant tree first reached with `th=None` start at the same constant,
  are rank deficient and stay −inf (Bateman). The clone label of `deep` passes distinct starts; a multi-start in `state()` would fix it generally.
- Since 11f35fc, Planck at 1 % (seeds 1, 2) often stays in a top-0 state 35-43 nats below the truth with v2's own moves (before the merge the
  chains reached the Wien-type MAP, truth − MAP = +2). The deep moves do not change `top`, so they inherit this.
- `bench_unified.deep` does not exist on graph-v2 yet; the deep suite was not run.

Queued after items 1-3 (coordinator, relaying an owner request; not started): `fast-path` — adaptive depth with early stopping inside the same posterior.
Start chains on the shallow space (linear roots + pairwise products); expand to deeper subgraphs only on evidence (a deep / screen proposal beating the MAP
by a fixed Bayes-factor threshold, or a fixed residual test); stop when all chains agree and no deeper proposal was accepted in M sweeps; thresholds fixed once.
State what is approximate (the stopping rule truncates the chain, not the prior) and report the posterior mass the deep moves would add.
Targets: linreg regimes in ~1-10 s with the same exact-support counts; classic and odd-term recovery unchanged against fa6b1a6. Report time and recovery
for linreg, classic, odd-term. Requested branch: `fast-path` cut from the latest graph-v2 (this session may only push to `deep-search`; needs the owner's OK).
