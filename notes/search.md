# Search misses (branch `search`)

Base: origin/graph-v2 05194ce (code fbadc8b). Scope: runs where the true structure scores above the MAP that `G.fast` returns. The target (prior, evidence) is untouched; only proposals, starts and the fast driver's exact checks change. Wall time is the speed runner's.
All numbers from one 4-core box, 4 processes, `OMP_NUM_THREADS=1`. Runs are deterministic given the code (a repeat of the suite gave identical rows), so differences between variants are not chain noise within a variant, but a variant that changes the RNG stream can flip a fragile case (G m1 m2 below).

## Suite and baseline
`search_suite.py` (17 runs): Poisson p = 50, N = 1000 (sp50a s2, sp50b s1, s2); nguyen10 seeds 0, 1; odd `exp(.5x1)+x2x3` seed 1; wide abs-noise normal(th; sig) x3, G m1 m2 (1/r2 - 1/r1) x3, Coulomb x2; classic Doppler 5% seed 2; Bateman 1% at N = 1000, seeds 0, 1.
Per run: the hand-built truth (several algebraic forms, best kept, polished) is scored with `Model.state`; d = truth lp - MAP lp. solved = recovered (bench_unified.check) or d <= .05.
Baseline (fbadc8b): 5/17 solved, 4/17 recovered, sum of positive gaps 179 nats, 526 s total.

## Diagnosis (baseline)
| runs | why the truth is missed |
|---|---|
| Poisson sp50a s2, sp50b s1, s2 (d = +27, +14, +44) | Phase 1 of `fast` runs `informed` only, which never changes the top. For p > 12 every chain starts at top 0 (greedy path / empty), so the whole phase is an identity-link search. The exp top is tried once, after the chains, on the top-0 MAP's roots. No deeper state beats that by 3 nats, so nothing follows. The truth is one informed add / swap away at top 1. |
| Coulomb s0, s1 (+10, +18) | Same start (`exp: mul(x1,x2) + x3 + x4` comes from the one-off flip). The expansion check adds one deeper root to the top-0 MAP. The step that pays is two roots at once (mul(x1,x2) -> ln x1 + ln x2: +7 / +8.5 nats; single swaps gain < 3). The fast scores at (normal, top 1) are linearised at y and rank that pair 190th; linearised at the shallow MAP's fit they rank it 3rd and the best-ranked pairs score +9 exactly. |
| nguyen10 s0, s1 (+4.5, +4.8) | Truth `sin(x1) cos(x2)` is not in the pool (screened out). Its log form `exp: ln(cos x2) + ln(sin x1)` was scored (132.05); the product form (138.56) is K = 1 at top 0: a top flip and a K change at once, which no move does. |
| normal(th; sig) s0, s1, s2 (+17.5, +8.2, +8.8) | Truth `exp: sq(x1/x2) + ln x2`. `sq(div(x1, x2))` is in the grammar but screened out of the pool; the chains must build it with `deep`. In s1 the MAP is the truth plus `ln(x1)`: the chain got there late and stopped before the delete. |
| Bateman N = 1000 s0, s1 (+0.4, +4.3) | Truth = two copies of `exp(c x)`. `informed` and `block` cannot add a second copy of a pool tree; only the `deep` clone label can. |
| G m1 m2 s0-s2 (recovered as two roots, d = +6) | The one-root form `m1 m2 (1/r1 - 1/r2)` is 6 nats above the recovered two-root form. Not reachable by one move. Fragile: 4 of the variants below lose one or two of these runs. |
| odd exp(.5x1)+x2x3 s1 (d = -0.07), Doppler (recovered) | Already at or above the truth on fbadc8b. |

## Variants (all on the 17-run suite; sub-branches are local, `search-<idea>`)
| variant | change | solved | recovered | sum d > 0 | total s | verdict |
|---|---|---|---|---|---|---|
| base | fbadc8b | 5 | 4 | 179 | 526 | |
| flip | new move `flip` (toggle the exp top, symmetric) in phase 1 and in the leaves-only stage, weight .1 | 7 | 6 | 96 | 582 | kept: the 3 Poisson runs |
| trig | flip + expansion check over fast-score top 30 adds and swaps (was adds) | 7 | 6 | 96 | 572 | dropped: nothing over flip |
| logprod | new move: exp(a + sum n_k ln e_k) <-> one product root (below) | 7 | 7 | 162 | 644 | kept: nguyen10 x2, the odd run |
| polish | `polish` may also drop a root (greedy, exact) | 6 | 5 | 171 | 597 | dropped: normal s1 only, and c2 gets it without |
| pt1 | tempering in phase 1 (betas 1, .4) | 5 | 4 | 136 | 615 | dropped: finds 1 of 3 Poisson runs at 6x its time |
| deepbi | `deep` contexts s * u(x_j), s / u(x_j) (product / ratio / trig pairs) | 3 | 2 | 193 | 563 | dropped: gains nguyen10 s0, loses G m1 m2 x2 and Doppler (the larger table dilutes the other labels) |
| c1 | flip + polish + logprod + pair lookahead (expansion check: each root replaced by the 5 best fast-table pairs) | 11 | 11 | 68 | 617 | Coulomb still not expanded: the fast table ranks the pair 190th |
| c2 | c1 + pilot: the full pool's working spaces are linearised at the shallow MAP's fitted mean (was y) | 14 | 13 | 30 | 568 | Coulomb x2, normal s0, s2, Bateman s1 |
| c2 - logprod | | 11 | 9 | 39 | 659 | logprod is needed |
| c2 - pair lookahead | | 14 | 13 | 30 | 552 | not needed once the pilot is in |
| c2 - polish | | 14 | 13 | 30 | 594 | not needed |
| c3 | flip + logprod + pilot | 14 | 13 | 30 | 565 | (by mistake also without the "product root grows by one factor" check; restored in c5) |
| c4 | c3 + final exact check: log / product images of the 30 best scored states | 15 | 14 | 25 | 580 | nguyen10 s0 |
| **c5** | c4 with the product-root check restored = branch head | **15** | **14** | **25** | **534** | promoted |

Not tried: annealed early stop, restarts from informed top-k (the pilot + exact checks cover the cases found), larger block moves beyond logprod.
Still open on the suite: G m1 m2 s1 (MAP `exp: exp(x4/x3) + ln(x1 x2) + ln x4`, d = +11.8; s0, s2 recovered as two roots, d = +6), Bateman s0 (d = +0.4, needs the second copy of `exp(c x)`).

## What changed in graph_eml.py (401 -> 420 lines; bench_unified.py 99, unchanged)
1. `flip`: MH move, proposes the same roots under the other top; symmetric, Hastings ratio 1. Phase 1 moves are informed .9 / flip .1. `wrap` keeps its own top toggle.
2. `logprod` (weight .04 in MOVES) with `img`: a deterministic map T on states. Top 1 with every root `ln(e_k)` and every fitted b_k within .25 of an integer n_k in +-{1, 2, 3} -> top 0 with the single root prod e_k^n_k (mul / div / sq / cube / inv, canonical order). Top 0 with one root -> top 1 with roots ln(factor) for each factor of the root. The move proposes T(x) only if T(T(x)) = x and accepts with the plain posterior ratio. T restricted to those states is an involution, so the kernel is reversible. b_k is a function of the structure (cached fit), so T is a function of the state.
3. Pilot: after phase 1 the full pool is built with working responses and weights taken at the shallow MAP's fitted mean instead of y. Only the fast scores (proposal weights, screens) change. The pool is fixed during the expanded run, so every Hastings ratio is computed with the same proposal distribution it was drawn from.
4. Final exact check in `fast`: the images T(s) of the 30 best scored states are scored. Like the existing expansion checks it adds states to the cache and never removes one.

Exactness checks (results/search_checks.jsonl): `kernelcheck` now includes flip (empirical log ratio 0.0, used 0.0; informed / block / wrap rows unchanged in form and passing); new `logprodcheck` (log state and product state propose each other with ratio 0, a non-involutive state and a state without image propose nothing); `deepcheck` (max detailed-balance violation 4e-19); `mixcheck` (max share difference .003 and .02, all moves incl. logprod).

## Full suites, c5 vs fbadc8b (same box, 4 shards; `python search_report.py c5 base`, rows in results/search_{c5,base}_SUITE.jsonl)
| suite | n | c5 recovered | base recovered | c5 rule | base rule | c5 median s | base median s | c5 mean s | base mean s | gained | lost | MAP lp up > .05 | down > .05 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sanity | 80 | 80 | 80 | - | - | 7.2 | 7.6 | 8.7 | 8.8 | 0 | 0 | 0 | 0 |
| odd | 16 | 16 | 15 | 16 | 15 | 44.1 | 31.9 | 71.8 | 63.9 | 1 | 0 | 3 | 2 |
| poisson | 48 | 23 | 18 | - | - | 20.4 | 17.4 | 21.3 | 25.7 | 5 | 0 | not recorded | not recorded |
| wide | 108 | 101 | 95 | 102 | 96 | 13.5 | 15.1 | 17.5 | 18.2 | 8 | 2 | 14 | 4 |
| classic | 240 | 212 | 212 | 210 | 209 | 17.6 | 18.9 | 19.7 | 22.2 | 1 | 1 | 37 | 5 |

Seconds are the generating-noise fit of each run. The c5 classic run shared the box with one 17-run suite for about 5 minutes (its times are if anything too high). The baseline counts equal the recorded graph-v2 rows (classic 212, wide 95, odd 15, poisson 18, sanity 80).
- Gained: Poisson sp50a s0, s2 and sp50b s0, s1, s2 at N = 1000 (12/24 -> 17/24 there). Wide abs noise: normal(th; sig) 3/3, Coulomb s1, s2, Gaussian exp(-x^2/2) s1, s2 (`exp: sq(x1)`, the top flip), relativistic mass rel s0. Classic: competitive inhibition 5% s0. Odd: `exp(.5x1)+x2x3` s1.
- Lost: wide G m1 m2 rel s0 and abs s1 (MAP 2.7 and 5.7 nats below the baseline's two-root form: search regressions); classic competitive inhibition 5% s1 (13 nats below the baseline's MAP).
- The odd gain is not a search gain: c5 returns the true form at 170.09 and no longer finds `mul(x2,x3) + sq(c + x1)` at 170.16. The score prefers the wrong form by 0.07 nats there.
- MAP lp: higher than the baseline's in 54 runs (median +6 to +7 nats on wide and classic; mostly product roots replacing log forms and the runs above), lower in 11. The 11: G m1 m2 x2 (-2.7, -5.7), competitive inhibition (-13.0, -0.2), Haldane 5% s0, s2 (-3.9, -4.3), Planck 1% s1 (-5.7), odd x1^2 x2 - x3 s1 (-4.1: the dearer encoding `mul(mul(x1,x2),x1)`), and three under 0.4 nats.
- Median time: lower on sanity, wide, classic; higher on poisson (20.4 vs 17.4 s; mean lower) and odd (44 vs 32 s; 16 runs, the two x1x2/x3^2 runs and ln(x1)*x2 take longer).
