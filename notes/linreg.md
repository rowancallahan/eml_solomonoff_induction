# Sparse regression in the graph model: all regimes (p up to 1000, interaction node, p > n)

Code: `linreg_mcmc.py` (sampler + baselines), `make_linreg_report.py`. Data: `results/linreg_ours.jsonl` (5 seeds x 12 regimes; the 10 regimes of `bench_linreg.REGIMES` plus p250 / p250_int). Figure: `figures/linreg.png`.
The first version (linear only, p = 100 / 500 / 1000, three priors) is kept in `notes/linreg_v1.md`, `linreg_mcmc_v1.py`, `results/linreg_ours_v1.jsonl`.

## Model and sampler
- The roots of the graph model are leaves x_j or mul nodes mul(x_a, x_b), a depth-1 EML-graph node (mul macro). a and b are collapsed under the g-prior (g = N); the evidence is the graph model's own `Graph.lev` (inherited, `Lin` subclasses `Graph`). Nothing else touches the data: no GLM, no lasso, no feature library.
- Prior: beta-binomial BB(1, U) per root type, U = p for leaves and p(p-1)/2 for mul nodes (a node costs about 2x the bits of a leaf). Support size is capped at N-2 and asserted on every state.
- Sampler: one locally informed MH chain (Zanella, Barker weights) over supports. Each iteration scores every neighbour from one k x k inverse and sufficient statistics: add leaf (p), delete (k), leaf swap (k p), add mul node (a, b), and for p > n the compound move below. Every accepted move is asserted against a direct refit of the new support.
- Interaction as a node: a mul node (a, b) can be added only when both a and b are already present (as leaf roots or as parents of nodes in S); deleting a node needs the reverse add to be legal, so the move set is symmetric. The pair enumeration is over present inputs only (m^2/2 <= 1225 columns at k = 50), never over all p^2 pairs.
- p > n compound grow/shrink (enabled when N < p): add a mul node (a present, b absent) together with the missing leaf b in one step (m p candidate columns, N = 50, so cheap); the reverse deletes a node with its sole-use parent leaf. Without it p500_n50_int recovered 3/5 exact; with it 5/5.
- Reported model = the highest-posterior state of the second half of the chain (MAP). Posterior mean = N/(N+1) OLS on that support (asserted); sd = sqrt(s^2 diag((ZtZ)^-1) N/(N+1)).
- Chain: start at the best single root. T = 200 / 400 / 600 / 1200 iterations for p = 100 / 250 / 500 / 1000 (+100 with an interaction), 8000 for p > n. One iteration = one informed move.
- Exact recovery = leaf support exact, no false mul nodes, and the true interaction node found (parents correct, coefficient within 0.3 of 1.5). Recovered = exact and every true coefficient (including the 1.5) within 3 posterior sd.
- Baselines: LassoCV(cv=5), ElasticNetCV(l1_ratio .2/.5/.8/.95, cv=5), oracle OLS on the true features (including the true interaction column). Lasso / elastic net are linear, so they cannot find the interaction (counted as not found).

## Results (5 seeds per regime; wall s per run with 4 runs in parallel)
| regime | method | exact recovery | recovered (+3 sd) | TP / k | FP | FP nodes | interaction | max coef err | test R2 | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| p100 | MCMC (ours) | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 0/0 | 0.015 | 0.990 | 0.2 |
| p100 | lasso | 0/5 | - | 5.0/5 | 16.4 | - | 0 | 0.027 | 0.990 | 0.0 |
| p100 | enet | 0/5 | - | 5.0/5 | 15.4 | - | 0 | 0.030 | 0.990 | 0.1 |
| p100 | oracle | 5/5 | 5/5 | 5.0/5 | 0.0 | - | 0 | 0.015 | 0.990 | 0.0 |
| p100_int | MCMC (ours) | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 5/5 | 0.016 | 0.990 | 0.4 |
| p100_int | lasso | 0/5 | - | 5.0/5 | 11.0 | - | 0/5 | 0.147 | 0.773 | 0.0 |
| p100_int | enet | 0/5 | - | 5.0/5 | 11.2 | - | 0/5 | 0.152 | 0.773 | 0.1 |
| p100_int | oracle | 5/5 | 5/5 | 5.0/5 | 0.0 | - | 5/5 | 0.016 | 0.990 | 0.0 |
| p250 | MCMC (ours) | 4/5 | 4/5 | 12.0/12 | 0.2 | 0.0 | 0/0 | 0.021 | 0.990 | 1.2 |
| p250 | lasso | 0/5 | - | 12.0/12 | 36.0 | - | 0 | 0.039 | 0.990 | 0.1 |
| p250 | enet | 0/5 | - | 12.0/12 | 36.0 | - | 0 | 0.040 | 0.990 | 0.2 |
| p250 | oracle | 5/5 | 5/5 | 12.0/12 | 0.0 | - | 0 | 0.021 | 0.990 | 0.0 |
| p250_int | MCMC (ours) | 4/5 | 4/5 | 12.0/12 | 0.2 | 0.0 | 5/5 | 0.024 | 0.990 | 1.7 |
| p250_int | lasso | 0/5 | - | 12.0/12 | 30.8 | - | 0/5 | 0.151 | 0.894 | 0.1 |
| p250_int | enet | 0/5 | - | 12.0/12 | 34.6 | - | 0/5 | 0.151 | 0.894 | 0.2 |
| p250_int | oracle | 5/5 | 5/5 | 12.0/12 | 0.0 | - | 5/5 | 0.024 | 0.990 | 0.0 |
| p500 | MCMC (ours) | 5/5 | 5/5 | 25.0/25 | 0.0 | 0.0 | 0/0 | 0.039 | 0.990 | 5.7 |
| p500 | lasso | 0/5 | - | 25.0/25 | 52.0 | - | 0 | 0.062 | 0.989 | 0.1 |
| p500 | enet | 0/5 | - | 25.0/25 | 58.0 | - | 0 | 0.064 | 0.989 | 0.5 |
| p500 | oracle | 5/5 | 5/5 | 25.0/25 | 0.0 | - | 0 | 0.039 | 0.990 | 0.0 |
| p500_int | MCMC (ours) | 4/5 | 4/5 | 25.0/25 | 0.2 | 0.0 | 5/5 | 0.039 | 0.990 | 7.0 |
| p500_int | lasso | 0/5 | - | 25.0/25 | 51.8 | - | 0/5 | 0.185 | 0.940 | 0.2 |
| p500_int | enet | 0/5 | - | 25.0/25 | 55.4 | - | 0/5 | 0.183 | 0.940 | 0.6 |
| p500_int | oracle | 5/5 | 5/5 | 25.0/25 | 0.0 | - | 5/5 | 0.039 | 0.990 | 0.0 |
| p1000 | MCMC (ours) | 5/5 | 5/5 | 50.0/50 | 0.0 | 0.0 | 0/0 | 0.062 | 0.990 | 64.1 |
| p1000 | lasso | 0/5 | - | 50.0/50 | 121.4 | - | 0 | 0.094 | 0.989 | 0.5 |
| p1000 | enet | 0/5 | - | 50.0/50 | 134.0 | - | 0 | 0.093 | 0.989 | 2.0 |
| p1000 | oracle | 5/5 | 5/5 | 50.0/50 | 0.0 | - | 0 | 0.062 | 0.990 | 0.0 |
| p1000_int | MCMC (ours) | 4/5 | 4/5 | 50.0/50 | 0.2 | 0.0 | 5/5 | 0.063 | 0.990 | 74.5 |
| p1000_int | lasso | 0/5 | - | 50.0/50 | 115.8 | - | 0/5 | 0.183 | 0.963 | 0.7 |
| p1000_int | enet | 0/5 | - | 50.0/50 | 122.0 | - | 0/5 | 0.186 | 0.963 | 2.8 |
| p1000_int | oracle | 5/5 | 5/5 | 50.0/50 | 0.0 | - | 5/5 | 0.063 | 0.990 | 0.0 |
| p500_n50 | MCMC (ours) | 5/5 | 3/5 | 5.0/5 | 0.0 | 0.0 | 0/0 | 0.175 | 0.988 | 29.6 |
| p500_n50 | lasso | 0/5 | - | 5.0/5 | 34.2 | - | 0 | 0.362 | 0.975 | 0.0 |
| p500_n50 | enet | 0/5 | - | 5.0/5 | 34.6 | - | 0 | 0.374 | 0.971 | 0.2 |
| p500_n50 | oracle | 5/5 | 3/5 | 5.0/5 | 0.0 | - | 0 | 0.175 | 0.988 | 0.0 |
| p500_n50_int | MCMC (ours) | 5/5 | 3/5 | 5.0/5 | 0.0 | 0.0 | 5/5 | 0.195 | 0.988 | 33.4 |
| p500_n50_int | lasso | 0/5 | - | 3.8/5 | 9.0 | - | 0/5 | 0.983 | 0.494 | 0.1 |
| p500_n50_int | enet | 0/5 | - | 4.2/5 | 15.0 | - | 0/5 | 1.121 | 0.480 | 0.3 |
| p500_n50_int | oracle | 5/5 | 3/5 | 5.0/5 | 0.0 | - | 5/5 | 0.195 | 0.988 | 0.0 |
| p1000_n50 | MCMC (ours) | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 0/0 | 0.072 | 0.989 | 59.4 |
| p1000_n50 | lasso | 0/5 | - | 5.0/5 | 31.4 | - | 0 | 0.756 | 0.950 | 0.1 |
| p1000_n50 | enet | 0/5 | - | 5.0/5 | 28.8 | - | 0 | 0.842 | 0.941 | 0.6 |
| p1000_n50 | oracle | 5/5 | 5/5 | 5.0/5 | 0.0 | - | 0 | 0.072 | 0.989 | 0.0 |
| p1000_n50_int | MCMC (ours) | 3/5 | 3/5 | 3.2/5 | 0.2 | 0.0 | 3/5 | 0.450 | 0.521 | 41.8 |
| p1000_n50_int | lasso | 0/5 | - | 3.6/5 | 18.0 | - | 0/5 | 1.762 | 0.262 | 0.1 |
| p1000_n50_int | enet | 0/5 | - | 4.0/5 | 44.0 | - | 0/5 | 1.713 | 0.234 | 0.7 |
| p1000_n50_int | oracle | 5/5 | 5/5 | 5.0/5 | 0.0 | - | 5/5 | 0.100 | 0.990 | 0.0 |

![linreg](../figures/linreg.png)

## Verdict
- Linear, N = 2000 (p100 / p250 / p500 / p1000): exact support in 5/5, 4/5, 5/5, 5/5 seeds. The single failure at p250 is one false positive. Zero misses anywhere. Lasso and elastic net include 16 to 134 extra inputs on every dataset and never recover the support, though their test R2 is nearly the same.
- With one interaction (p100 / p250 / p500 / p1000, N = 2000): exact support plus the interaction node in 5/5, 4/5, 4/5, 4/5. In all 20 runs the true mul node was found, with no false nodes. The misses are single false-positive leaf inputs (p250 seed 4, p500_int seed 3, p1000_int seed 2). Test R2 is 0.990 = the oracle's; lasso / elastic net reach only 0.77 to 0.96 because they cannot represent x_a x_b.
- p > n, no interaction: p1000_n50 5/5 and p500_n50 5/5 exact support. The 3-sd test passes only 3/5 for p500_n50, the same 3/5 as the oracle OLS, so that is the normal-sd criterion being too tight at N = 50, not a recovery failure.
- p > n with interaction: p500_n50_int 5/5 exact and interaction found; p1000_n50_int only 3/5. The two failures (seeds 0 and 1) are search failures, not posterior failures: the true support has log posterior -114 and -101, the chain sits at -145 and -132 (1 to 3 roots). The landscape needs the interaction node and all five leaves before the evidence pays off; intermediate states are 5 to 30 nats lower. In those seeds 8000 informed iterations did not cross the barrier. Lasso / elastic net also fail there (test R2 0.23 to 0.26).
- Tried and did not fix seeds 0 and 1: parallel tempering on the likelihood only (hot replicas collapse to K = 1 under the sparse prior), tempering the whole log posterior (6 and 12 replicas, down to beta 0.02; 8 replicas to beta 0.25 ran > 18 min without success), 8 multi-start chains at the top single-root evidences, and a weaker BB(1,1) prior (found the truth for seed 0 only, and it is the setting that gave false positives in v1). None are in the shipped sampler.
- Cost: p1000 takes about 1 min per run (pair columns over present inputs add to the k^2 p linear algebra). No regime hit a memory or time limit.
- Caveats: 5 seeds per regime; independent N(0,1) columns, SNR 10; the single p250 / p500_int / p1000_int false positives were not diagnosed further (a borderline null input, as in v1). A pool-based version that cached mul-node columns ran out of memory budget, so node statistics are recomputed per state.

## Needed changes in graph_eml.py (not made; branch rule)
1. Allow K up to p (kmax cap off) and replace the `K ~ Poisson(1)` root prior by the per-type beta-binomial `lbb` here.
2. Roots that are a leaf or `mul(leaf, leaf)` should be scored with the informed add / delete / swap tables of `Lin.nbr` (sufficient statistics, one inverse per state) instead of QR refits per candidate.
3. For p > n, add the compound "node + missing parent leaf" move; it is the graph model's grow move with a leaf child inserted in the same step.

## Robustness: correlated design and low SNR (p = 100 and 500, linear, N = 2000, 5 seeds)
Generated locally by `simc` in `linreg_mcmc.py`: AR(1) columns with rho = 0.5 / 0.9, or SNR 2 (independent columns); same coefficient scheme as `bench_linreg.sim`. Chain length T = 200 / 600 (3000 for rho = 0.9). Same columns as the main table.

| regime | method | exact recovery | recovered (+3 sd) | TP / k | FP | FP nodes | interaction | max coef err | test R2 | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| p100_rho0.5 | MCMC (ours) | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 0/0 | 0.018 | 0.990 | 0.3 |
| p100_rho0.5 | lasso | 0/5 | - | 5.0/5 | 12.0 | - | 0 | 0.031 | 0.990 | 0.0 |
| p100_rho0.5 | enet | 0/5 | - | 5.0/5 | 12.4 | - | 0 | 0.032 | 0.990 | 0.1 |
| p100_rho0.5 | oracle | 5/5 | 5/5 | 5.0/5 | 0.0 | - | 0 | 0.018 | 0.990 | 0.0 |
| p100_rho0.9 | MCMC (ours) | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 0/0 | 0.016 | 0.990 | 4.4 |
| p100_rho0.9 | lasso | 0/5 | - | 5.0/5 | 14.0 | - | 0 | 0.046 | 0.990 | 0.0 |
| p100_rho0.9 | enet | 0/5 | - | 5.0/5 | 14.6 | - | 0 | 0.053 | 0.990 | 0.1 |
| p100_rho0.9 | oracle | 5/5 | 5/5 | 5.0/5 | 0.0 | - | 0 | 0.016 | 0.990 | 0.0 |
| p100_snr2 | MCMC (ours) | 5/5 | 5/5 | 5.0/5 | 0.0 | 0.0 | 0/0 | 0.072 | 0.800 | 0.3 |
| p100_snr2 | lasso | 0/5 | - | 5.0/5 | 13.2 | - | 0 | 0.143 | 0.799 | 0.0 |
| p100_snr2 | enet | 0/5 | - | 5.0/5 | 15.4 | - | 0 | 0.147 | 0.799 | 0.1 |
| p100_snr2 | oracle | 5/5 | 5/5 | 5.0/5 | 0.0 | - | 0 | 0.072 | 0.800 | 0.0 |
| p500_rho0.5 | MCMC (ours) | 4/5 | 4/5 | 25.0/25 | 0.2 | 0.0 | 0/0 | 0.041 | 0.990 | 6.6 |
| p500_rho0.5 | lasso | 0/5 | - | 25.0/25 | 65.8 | - | 0 | 0.064 | 0.989 | 0.2 |
| p500_rho0.5 | enet | 0/5 | - | 25.0/25 | 73.4 | - | 0 | 0.065 | 0.989 | 0.6 |
| p500_rho0.5 | oracle | 5/5 | 5/5 | 25.0/25 | 0.0 | - | 0 | 0.041 | 0.990 | 0.0 |
| p500_rho0.9 | MCMC (ours) | 5/5 | 5/5 | 25.0/25 | 0.0 | 0.0 | 0/0 | 0.068 | 0.990 | 43.7 |
| p500_rho0.9 | lasso | 0/5 | - | 25.0/25 | 67.4 | - | 0 | 0.132 | 0.989 | 0.3 |
| p500_rho0.9 | enet | 0/5 | - | 25.0/25 | 77.0 | - | 0 | 0.144 | 0.989 | 1.1 |
| p500_rho0.9 | oracle | 5/5 | 5/5 | 25.0/25 | 0.0 | - | 0 | 0.068 | 0.990 | 0.0 |
| p500_snr2 | MCMC (ours) | 5/5 | 5/5 | 25.0/25 | 0.0 | 0.0 | 0/0 | 0.189 | 0.792 | 6.8 |
| p500_snr2 | lasso | 0/5 | - | 25.0/25 | 49.0 | - | 0 | 0.317 | 0.783 | 0.2 |
| p500_snr2 | enet | 0/5 | - | 25.0/25 | 56.2 | - | 0 | 0.327 | 0.783 | 0.9 |
| p500_snr2 | oracle | 5/5 | 5/5 | 25.0/25 | 0.0 | - | 0 | 0.189 | 0.792 | 0.0 |

- rho = 0.5 and SNR 2: exact support in 5/5, 5/5 (p100) and 4/5, 5/5 (p500); the one miss is a single false positive. Lasso / elastic net again add 12 to 73 inputs.
- rho = 0.9: exact support 5/5 at p100 and p500, but only after lengthening the chain. With the default T = 600 at p500 the chain had not converged (0/5 exact; 1 to 8 extra inputs, log posterior 36 nats below the truth for seed 0), and it converged after about 500 to 1000 iterations. At p100, T = 200 gave 4/5. So the burn-in grows with correlation; the T used in the main table (chosen from the independent design) is too short for strongly correlated columns.
- The same short-chain effect may explain some single false positives in the main table: re-running p500_int seed 3 with T = 3000 gives exact recovery. p250 / p250_int seed 4 still has one false positive at T = 3000, so that one is the posterior, not the chain. The other main-table rows were not re-run with longer chains.
- Oracle OLS and our test R2 are equal in all of these; at SNR 2 both reach 0.79 to 0.80 and lasso 0.78.
