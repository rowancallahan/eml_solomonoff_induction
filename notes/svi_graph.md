# SVI for the graph model (svi_graph.py, bench_svi.py)

Same model as graph_eml.py (funnel layers, full categorical logits per slot, all-to-all + skip wiring) in NumPyro with plates.
Guide: mean-field Gumbel-softmax categoricals per slot / op / root, Normal b, a, LogNormal sigma. Temperature 2 -> 0.2, Adam with decay
(0.3 -> 0.03), 8 particles, 3000 steps. Source dropout (`m`): random m alternatives per layer per step plus the current argmax; biased
(docstring). Snap = argmax -> graph_eml state, then greedy removal of roots on the exact `graph_eml` log posterior. Every number below
is the exact graph_eml score / refit of the snapped graph, never the ELBO.

What had to change from the unfinished file (each was needed, found by testing on a p=5..30 toy):
- Concrete density as the KL: did not learn. Replaced by the Jang-style surrogate (log p - log q = sum_i x_i (log p_i - log q_i)); the
  log_prob in `Concrete` is therefore NOT the Maddison density.
- Root gates z_k: collapsed to the null model (absorbing: closed gate = no gradient). Removed; roots are pruned by exact scoring instead.
- One particle: noisy, wrong supports. 8 particles + lr 0.3 fixed the toy. Hyperparameters were tuned on that toy, not on the benchmarks.
- Per-source unary pass then gather (3x faster than evaluating all 9 unaries per alternative) when no dropout.

## 1. Correctness (N=200, graph widths (6,3), kmax = p+2; MCMC 40 sweeps x 2 chains, SVI-init+MCMC 20 sweeps, SVI 1500 steps / 3000 on classics)
Recovered = same criteria as bench_unified (terms equal truth for sanity; noiseless refit of the snapped structure < 1e-6 for classics).
Time includes both families for SVI.

|case|n|svi rec / s|svi+mcmc rec / s|mcmc rec / s|
|-|-|-|-|-|
|lin p=3 dense=False|3|3/3, 26s|3/3, 27s|3/3, 2s|
|lin p=3 dense=True|3|2/3, 20s|3/3, 21s|3/3, 2s|
|lin p=5 dense=False|3|3/3, 27s|3/3, 28s|3/3, 2s|
|lin p=5 dense=True|3|3/3, 23s|3/3, 24s|3/3, 2s|
|lin p=10 dense=False|3|2/3, 28s|3/3, 29s|3/3, 3s|
|lin p=10 dense=True|3|1/3, 23s|3/3, 24s|3/3, 3s|
|allometric p=1 dense=None|3|2/3, 41s|2/3, 42s|3/3, 3s|
|powlaw2 p=2 dense=None|3|1/3, 43s|3/3, 44s|3/3, 4s|
|**total**||17/24|23/24|24/24|

### 5 classic equations (seed 0, 1% noise, 1 run each)

|case|n|svi rec / s|svi+mcmc rec / s|mcmc rec / s|
|-|-|-|-|-|
|kinetic m v^2/2|1|1/1, 94s|1/1, 95s|1/1, 3s|
|gravity G m1 m2/r^2|1|0/1, 86s|0/1, 87s|1/1, 4s|
|ideal gas n R T/V|1|0/1, 84s|1/1, 85s|1/1, 4s|
|allometric 3.4 M^0.75|1|0/1, 84s|0/1, 85s|0/1, 3s|
|Michaelis-Menten 2 S/(0.5 + S)|1|0/1, 79s|1/1, 80s|0/1, 4s|
|**total**||1/5|3/5|3/5|


## 2. Scaling (sparse linear truth: 3-5 true inputs among p, N=300, noise sd 0.5, widths (8,4), K=6 roots; dropout m=2048 for p>100; 3000 steps)
Support = x_j that survive in the pruned graph; "found" counts true inputs, fp counts all other x_j. 4 CPU cores, 2 used.
Figure: figures/svi_scaling.png. Raw rows: results/svi_scale*.jsonl; baseline on the identical data: results/svi_lasso.jsonl.

|p|runs|true inputs found|fp after prune|fp raw snap|minutes|step s|peak GB|
|-|-|-|-|-|-|-|-|
|100|3|11/12|0|4|4.4|0.08|0.9|
|1000|2|5/7|0|7|17.0|0.34|1.4|
|10000|2|4/7|0|1|17.1|0.34|2.6|
|50000|1|1/3|0|0|38.5|0.77|6.1|


Baseline (LassoCV, same data, 12 runs): all true inputs found at every p (12/12 runs), but with 2-38 false positives per run
(median 9), 0.0 s at p=100 to ~10 s at p=50000.

## Verdict
- Small p: MCMC alone is better. SVI-snap alone recovers 17/24 sanity cases (MCMC 24/24) and 1/5 classics (MCMC 3/5), and takes 20-90 s
  against 2-4 s. SVI as an initializer for MCMC gives 23/24 and 3/5: no better than MCMC alone beyond noise (relative to MCMC alone it
  gained Michaelis-Menten (n=1) and lost allometric p=1 on one seed), and it costs 10-25x the time. Do not use SVI at this size.
- Large p: this is the only regime where SVI is the thing that runs at all (graph_eml MCMC's pair move needs a p x p Gram matrix:
  0.8 GB at 10^4, 20 GB at 5x10^4; not run). The graph SVI scales in time ~ m, not p (0.3-0.8 s/step, 17 min at 10^3-10^4, 38 min at
  5x10^4) and memory ~ p (6 GB at 5x10^4). After exact pruning it has zero false positives in all 8 runs, but it misses true inputs and
  the miss rate grows with p: 11/12 (p=100), 5/7 (10^3), 4/7 (10^4), 1/3 (5x10^4). This follows from the dropout: at p=10^4 a given true
  alternative is visible in ~2% of steps; the argmax-always-visible rule only protects alternatives already chosen.
- Against Lasso on a sparse linear truth, SVI loses: Lasso finds every true input in seconds, with false positives (a prune by exact score was not tried on the Lasso output). The honest case for graph SVI is not linear support recovery but
  nonlinear / compositional structure at large p, which was NOT tested here (all scale truths are linear).
- Caveats: few seeds (1-3 per cell, 1 at p=5x10^4), one set of untuned-per-task hyperparameters, classics n=1 per equation. The p=100
  point and sanity table may shift by a case or two with other seeds.
