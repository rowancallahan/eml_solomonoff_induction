# sampler-check: status (paused, work in progress)

Goal: show that graph-v2's custom MCMC (`graph_eml.run`) samples its own target, by comparison with exact enumeration and NumPyro.

## Done
- `sampler_check.py` (one file, graph_eml.py not edited). Per tiny dataset (5: linear, exp, product, powerlaw, counts; N = 30):
  - finite set S: top x multisets of <= 2 canonical trees with <= 2 operation nodes in total (8k states for p = 1, ~28k for p = 2);
  - `Trunc(G.Model)`: same model, evidence 0 outside S (overrides `fit`), so the custom chain's MH stays exact on S;
  - exact posterior: every state of S scored by `Model.state` (about 3 s);
  - custom: `G.run` with all moves + tempering, cold-chain frequencies;
  - NumPyro: sites `top`, plate of 2 root slots `r`, the collapsed score as a `factor` (table), DiscreteHMCGibbs;
  - per-move stationarity test: start from exact draws, apply one move 3 times, law must stay the exact one (localises a wrong MH ratio).
- Smoke test only (2 chains x 300 sweeps, dataset 1): runs end to end in 1 min; TV assert failed there, as expected at that sample size.
  **No full-size run yet, so there is no result on whether the sampler is correct.**
- Reading of the six moves' MH ratios (informed, block, screen, indep, edit, wrap): no error found by inspection.

## Known limits of the design
- The NumPyro model takes prior + collapsed evidence from graph_eml's own `Model.state` (a lookup table). It checks the sampler,
  not the evidence formula or the prior.
- `Model.state` caches a structure's Laplace fit from the constants of its first visit, so the target can depend on visiting order.
  Exact enumeration is done on the chain's own cache after the run. Not yet measured: the difference against a fresh model.
- Non-states have score -1e4 (not -inf) in the NumPyro table, because DiscreteHMCGibbs starts from a random prior draw.

## Next
1. Full run: `python sampler_check.py` (all 5, 4 processes; settings at the top: 8 chains x 6000 sweeps, 20000 stationarity starts).
   Time it first on one dataset (`python sampler_check.py 1`); the stationarity loop and NumPyro (4 x 15000) dominate; reduce if > 15 min.
   Output: `results/sampler_check.jsonl`; asserts TV(exact, custom) < 0.02.
2. If TV fails: read `stat[move].tv` against `stat_null_median_q99` to find the move; write the fix for graph-v2 in the notes.
3. Measure the cache-order effect: max |lp(chain cache) - lp(fresh model)| over S.
4. Lean: statement of detailed balance for one MH kernel over Rat (finite state space, weights pi, proposal q, acceptance min(1, ratio)).
5. `notes/sampler_check.md` with the table (TV, top-structure probabilities with MC error) and a plain verdict; message the coordinator.
