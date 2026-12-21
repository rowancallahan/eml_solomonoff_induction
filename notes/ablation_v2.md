# Ablation of graph v2 (branch graph-ablation)

Driver `ablate_v2.py` runs code from origin/graph-v2 (worktree at 11f35fc, a later commit than a42779f; no v2 file edited). Data `results/ablate_v2_{moves,budget}.jsonl`.
Same subset as notes/ablation.md: 12 classic (1% noise) x 3 seeds = 36 fits, 4 sanity cases (lin p3 sparse, lin p5 dense, allometric, 2-var power law) x 3 seeds = 12 fits.
Classic = bench_unified.check (refit, 1e-6); sanity = exactly the true roots (and exp top for the log-link cases). Secs = wall per fit with 4 chains x 2 temperatures, including the second noise-model run that v2 `fit` does when y > 0. Default: sweeps 40, chains 4.

| config | classic rec. (36) | sanity exact (12) | secs/fit |
|---|---|---|---|
| (a) v2 default | .67 | 1.00 | 15 |
| (b) library proposals off (-screen -indep; pool stays) | .67 | 1.00 | 16 |
| (b') no shallow library at all (`level=-1`, leaves only) | .11 | .67 | 2 |
| (c) -informed (add/delete/swap) | .67 | 1.00 | 15 |
| (c') all root add/delete off (-informed -block -screen -indep) | .67 | .50 | 11 |
| -block | .69 | .92 | 15 |
| -edit | .67 | 1.00 | 15 |
| -wrap | .67 | 1.00 | 16 |
| (d) budget 1x (40 sweeps) | .67 | 1.00 | 15 |
| (d) budget 2x (80) | .67 | 1.00 | 21 |
| (d) budget 4x (160) | .67 | 1.00 | 32 |

Per equation (recovered / 3; same in every row except where listed):
- 0/3 in every config: relativistic, Planck, competitive inhibition, Bateman.
- 3/3 in default, (b), (c), (c'), 2x, 4x: Michaelis-Menten, gravity, Arrhenius, pendulum, ideal gas, kinetic, logistic, damped oscillation. All sanity cases pass except in (c') (lin p3 and p5 fail 0/3, allometric and power law still pass).
- Leaves-only library (b'): gravity, pendulum, ideal gas, kinetic, damped 0/3; MM 1/3, Arrhenius 2/3, logistic 1/3; sanity lin 3/3, allometric 1/3, power law 1/3.

## Findings
- v2 doubles v1's classic recovery (.67 vs .31) and keeps sanity at 1.00 at less than half the time of v1 with atoms (15 s vs 36 s). It recovers MM, Arrhenius, logistic and damped, which v1 never did. The four failures (relativistic, Planck, competitive inhibition, Bateman) fail at every budget and in every ablation.
- Budget is saturated: 4x sweeps gives identical recovery at 2x the time; 1x is enough.
- The shallow library is essential in v2 (leaves-only: .11 / .67): unlike v1, where atoms did nothing, v2 needs the pool of shallow trees. But the *proposal* moves that use the library (screen, indep) are redundant with informed/block, which also draw from the pool: removing them changes nothing.
- Root add/delete is redundant across several moves: dropping `informed` alone costs nothing; dropping all four K-changing moves keeps classic at .67 (chains start at the screen's best state) but breaks linear sanity (.50: multi-term models are not reached). `block` is the one that matters for sanity (-block: .92) and costs a couple of seeds only; its removal gave +.02 classic (one fit, noise).
- edit and wrap: no effect on this subset (they matter for targets outside it, e.g. deeper trees; not tested).

## Recommendation
Keep the v2 defaults (sweeps 40, chains 4); 20-40 sweeps should be enough, but the lower end was not run. Keep the shallow library and `informed` + `block`. `screen`/`indep`/`edit`/`wrap` could be dropped for speed with no recovery loss on this subset, but the evidence is only 48 fits per cell, so keep them unless time matters. Open problem: relativistic mass, Planck, competitive inhibition and Bateman are never found by any config; look at their scores (does the truth outscore the MAP?) before blaming search.
