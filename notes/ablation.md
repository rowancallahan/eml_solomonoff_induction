# Ablation of graph_eml.py (branch graph-ablation)

Driver `ablate.py` (graph_eml.py / bench_unified.py untouched); data `results/ablate_{moves,budget,prior,widths}.jsonl`; figure `figures/ablation.png`.
Subset: 12 classic targets (noise 1%) x 3 seeds = 36 fits, plus 4 sanity cases (lin p=3 sparse, lin p=5 dense, allometric, 2-var power law) x 3 seeds = 12 fits.
Classic recovery = bench_unified.check (refit to noiseless f, tol 1e-6); sanity = exact feature set. Secs = mean wall per fit (one core, atoms library cached, so excludes library build). Default = sweeps 40, chains 3, widths (6,3), kmax 4.

| group | config | classic rec. (36) | sanity exact (12) | secs/fit |
|---|---|---|---|---|
| moves | all (default) | .31 | .92 | 36 |
| moves | gibbs only | .42 | .25 | 24 |
| moves | -gibbs | .31 | .75 | 33 |
| moves | -grow | .31 | .92 | 27 |
| moves | -shrink | .31 | .92 | 33 |
| moves | -radd | .44 | .25 | 15 |
| moves | -rdel | .31 | .92 | 33 |
| moves | -pair | .33 | .83 | 25 |
| budget | 20x1 / 20x3 / 20x6 | .33 / .33 / .31 | .83 / .92 / .92 | 6 / 15 / 31 |
| budget | 40x1 / 40x3 / 40x6 | .31 / .31 / .31 | .92 / .92 / .92 | 9 / 27 / 56 |
| budget | 80x1 / 80x3 / 80x6 | .31 / .31 / .31 | .92 / .92 / .92 | 18 / 53 / 110 |
| prior | structure bits x0.5 | .31 | 1.00 | 30 |
| prior | structure bits x2 | .31 | .75 | 32 |
| prior | kmax 2 / kmax 6 | .36 / .31 | .92 / .92 | 26 / 28 |
| prior | float leaf log2 N | .31 | .92 | 27 |
| prior | rationals only (no freed floats) | .31 | .92 | 26 |
| prior | rational code length (with / without floats) | .31 / .31 | .92 / .92 | 28 / 28 |
| widths | (6,3) / (12,4) / (24,8,3) | .31 / .31 / .31 | .92 / .92 / .92 | 30 / 31 / 33 |

Caveats. The snapshot of graph_eml.py has no depth-shrinkage (alpha) or IBP width prior, and adding them changes the grow/shrink MH ratios, so I did not fake them: "alpha" is a scale on all structure bits (op, unary, source codes), "width prior strength" is kmax. Float cost and rationals-only need a copy of `fit` (`fit2` in ablate.py); the rational code length changes only the 8 constant leaves' source cost. Fits per cell: 36 (classic) / 12 (sanity), so one fit is 3 / 8 points; differences of a few points are noise.

## Findings
- **Recovery is flat.** Every config except those that remove root birth solves the same 4 targets (kinetic, pendulum, ideal gas always; gravity 2/3). The other 8 (relativistic, Planck, competitive inhibition, Bateman, Arrhenius, logistic, damped, Michaelis-Menten) fail in every config, including 80x6 sweeps and (24,8,3). The limit is the prior/model (or atoms), not search budget or width.
- **radd is the only move that matters, in both directions.** Without it (and gibbs-only) classic recovery rises to .42-.44 (Michaelis-Menten and damped oscillation become 3/3) but sanity drops to .25: it cannot build a multi-feature linear model. With it the sampler gets multi-root sums that beat the single-tree truth on evidence for MM/damped, i.e. wrong structures win under the current prior. This is a prior issue (K root terms are too cheap vs a deep tree), not a mixing issue.
- grow/shrink/rdel change nothing in recovery; -grow and -pair are 25-30% faster. -gibbs costs sanity (.75). -pair costs a little (.83).
- **Budget:** 20x1 gives the same results as 80x6 at 1/18 the time on this subset (only sanity .83 vs .92 at 20x1; 20x3 is .92). Search has converged long before the default budget; the default is 2-4x more than needed.
- **Priors:** structure bits x0.5 gave sanity 1.00 (not a significant gain, 1 fit), x2 hurts (.75). Float cost, rationals-only and the rational code length are all inert here: they only touch the post-hoc "freed constants" choice, and the recovery check refits constants anyway. kmax 2 = .36 (one more fit than default).
- Widths (6,3), (12,4), (24,8,3): identical recovery, 9% slower for the widest.

## Atoms OFF (coordinator request): no macro library, graph builds every subgraph itself
Sweeps 40 / 80 / 160 (1x/2x/4x), 3 chains, same 12 classic + 4 sanity x 3 seeds. "On" = default atoms (1x = moves/all, 2x = budget s80xc3, 4x = atoms on 4x). Cells: recovered/3 and mean secs per fit; secs EXCLUDE the library build (cached; it adds more to "on").

| target | on 1x | on 2x | on 4x | off 1x | off 2x | off 4x |
|---|---|---|---|---|---|---|
| relativistic, Planck, competitive inhib., Bateman, Arrhenius, logistic, damped | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| gravity | 2/3 | 2/3 | 2/3 | 3/3 | 3/3 | 3/3 |
| Michaelis-Menten | 0/3 | 0/3 | 0/3 | 0/3 | 2/3 | 3/3 |
| ideal gas, pendulum, kinetic | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| sanity lin p3, lin p5, allometric | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| sanity power law 2 vars | 2/3 | 2/3 | 2/3 | 3/3 | 3/3 | 3/3 |
| **classic rec. (36) / sanity (12)** | .31/.92 | .31/.92 | .31/.92 | .33/1.00 | .39/1.00 | .42/1.00 |
| **secs per fit (mean)** | 36 | 53 (80x3) | 108 | 4 | 8 | 15 |

Verdict: atoms are not helping. Without them recovery is equal or better (gravity, power law, and Michaelis-Menten improves with sweeps: 0 -> 2 -> 3 of 3), and a fit is ~9x faster at equal sweeps (4 s vs 36 s, before counting the library build). With atoms, 4x sweeps change nothing; without, more sweeps keep helping (.33 -> .39 -> .42). The 7 hard equations fail either way (relativistic, Planck, competitive inhibition, Bateman, Arrhenius, logistic, damped), so atoms do not unlock them. Caveat: 3 seeds, one noise level, and only p <= 4 targets here (atoms are disabled for p > 4 by design).

**Updated recommendation:** default to atoms OFF with sweeps 80-160 x 3 chains (8-15 s/fit). Keep the move set; keep radd.

## Recommendation (before the atoms result; see the atoms section for the updated default)
Keep all moves except consider dropping `grow`/`pair` for speed only if the graph-model branch needs it (no recovery cost seen for grow; pair costs ~1 sanity fit). Do NOT drop radd/gibbs. Lower the default budget to sweeps 20-40 x chains 3 (20x3: .33 / .92, 15s vs 36s, i.e. 2.4x faster, no loss). Keep widths (6,3) (bigger funnels cost time and gain nothing here) and kmax 4 (kmax 2 is within noise). Leave float and rational constant costs as they are. Nothing here clearly beats the current default on recovery, so nothing needs merging except the cheaper budget. The real bottleneck is the 8 failing classics, and the evidence points at the root-count/deep-tree prior balance (radd variants find the right form for MM and damped), which is a modelling change for graph-model, not a tuning knob.
