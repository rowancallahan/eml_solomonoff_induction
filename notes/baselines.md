# Baselines (baselines.py): exact posterior and the paper's v16 trainer
Data, targets, strict `bench.recovered` test: bench.py's (N=200, x~U[.2,2], y=1+2 std(f)+N(0,.05)), seeds 0-2. Shared CPU: timings +-30%.

**Exact enumeration** (`python baselines.py enum 2 3 4`). All canonical trees of depth <= D in eml_svi's space (slot = subtree | x | 1),
built bottom-up (#nodes(k) = (2 + #nodes(k-1))^2); checked against brute force over every raw gate config with `eml_svi.canonical`
(D=2: 36, D=3: 1444 keys, identical sets) and against `key_tree` values. Score = BIC of eml_svi's likelihood
(y ~ N(a + b Re f, s), 0 ~ N(b Im f, s), i.e. 2N obs): a, b closed-form least squares, s profiled, k = 3 (2 for constant trees)
+ exact log prior: E_v[prod_d pi_d^n1_d (1-pi_d)^n0_d] * 2^-(#terminals), pi_d = cumprod(v), v_l ~ Beta(1,1) INTEGRATED OUT exactly
(Gauss-Legendre); prior sums to 1 over canonical trees (asserted). Mass = exact posterior over the tree set.

| canonical trees | D=1: 4 | D=2: 36 | D=3: 1,444 | D=4: 2,090,916 | D=5: 4.4e12 | D=6: 1.9e25 |
Time (all 10 targets per seed): D=2 3 ms, D=3 30 ms, D=4 ~25 s (numpy, chunked). D=5 would be ~2e6x D=4: infeasible.

(Counts = seeds recovered out of 3; recovered fn = posterior mass of all top-50 trees passing `recovered`.)
Exact MAP recovers 16/18 (D=2), 22/24 (D=3), 28/30 (D=4). Failures are benchmark/likelihood issues:
- exp(exp(x)), seeds 1,2: MAP = exp(exp(x)) - ln x = eml(eml(x,1),x). Same prior as the truth (x and 1 both cost 1/2) and the
  ln x term is ~1e-3 of the signal range (f up to e^7.4), below noise: true tree is rank 2-4, mass ~.2-.3. Unidentifiable at NOISE=.05.
- ln(x) is affine-equivalent to e - ln(x) = eml(1,x): its real dmin is 1, not 3 (MAP is the depth-1 tree at D=3,4).
- Mass splits over equivalent canonical trees (MAP key mass < .5, recovered function .5-.99): score SVI on functions, not keys.

**Paper baseline** (`python baselines.py paper 2 3 4 [strict]`): JAX port of PyTorch_v16_final: per-slot leaf softmax(L/tau) over
{1,x}; gate s = sigmoid(G/tau), s->1 terminal, else child; complex128, nan_to_num + clamp 1e300 after each eml; loss = MSE (imag
penalized) + 1e-4 relu(|v|-50)^2; Adam lr .01, grad-norm clip 1, skip non-finite steps; search 6000 it at tau=2.5 keeping the
best-soft checkpoint; hardening 2000 it from it with fresh Adam, tau = 2.5(.01/2.5)^(t^2), lr .01 max(.01,(1-t)^2), entropy +
binarity penalties .02t (uncertainty power 1); snap argmax / G>=0. v16 inits cycled over 16 vmapped restarts (biased, uniform,
x-biased, random_hot). Affine head: a, b are 2 extra params trained jointly by Adam (init 0, 1); at snap a, b by least squares;
pick restart with lowest snapped MSE. Omitted: v16's early-exit/plateau rules and NaN-restart reloads (run full schedule).
"ours" = eml_svi's tree space (terminal {1,x} at every slot); "strict" = v16 proper (x only at the bottom, internal terminal 1).
Port check (noiseless y=f_tree, no affine): strict recovers e-x 16/16, e^e/x 14/16, ln x (D=3) 1/16 restarts (paper: 100%, ~25%).

| target (dmin) | exact MAP rec D=2,3,4 | MAP mass D=4 (recovered fn) | paper "ours" D=2,3,4 | paper strict D=2,3,4 (*=unrepresentable) |
|---|---|---|---|---|
| exp(x) (1)       | 3 3 3 | .82 (.99) | 3 3 3 | 0* 0 0* |
| e-ln(x) (1)      | 3 3 3 | .81 (.98) | 3 2 3 | 0* 0 0* |
| exp(x)-ln(x) (1) | 3 3 3 | .98 (1.0) | 3 3 3 | 0* 0 0* |
| x (2)            | 3 3 3 | .60 (.96) | 0 0 0 | 0 0* 3 |
| 1/x (2)          | 3 3 3 | .43 (.76) | 2 0 0 | 3 0* 0 |
| exp(exp(x)) (2)  | 1 1 1 | .31 (.33) | 0 0 1 | 0 0* 0* |
| ln(x) (3)        | - 3 3 | .81 (.98) | - 0 3 | - 2 0* |
| exp(-x) (3)      | - 3 3 | .27 (.56) | - 1 0 | - 3 0* |
| ln(e-ln(x)) (4)  | - - 3 | .62 (.96) | - - 0 | - - 1 |
| exp(-exp(x)) (4) | - - 3 | .26 (.52) | - - 0 | - - 1 |
| total (of 3/seed) | 16/18 22/24 28/30 | | 11/18 9/24 13/30 | 3/18 5/24 5/30 |
Wall time/run (16 restarts x 8000 steps): ~11 s D=2, ~18 s D=3, ~40 s D=4. "Any restart recovered" == best-MSE pick in 144/144
runs: failures are optimizer failures (restarts converge to the same wrong tree, e.g. x -> e - ln(e - ln x), MSE .12 vs .0025),
not selection. Soft fits reach noise-level MSE at tau=2.5 (blends of {1,x} + affine head), then the snap breaks them. Variable
projection (LS a,b each step, `vp`) is worse: loss is invariant to how much x leaks through a soft leaf (x, D=2: 15/16 -> constants).
Strict on representable (target, D) only: 3/9 (D=2), 5/15 (D=3), 5/12 (D=4). D=4 numbers include the 2 targets added to bench later.
