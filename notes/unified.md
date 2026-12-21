# Unified graph model (graph_eml.py): results and verdict

Model: one MCMC over a funnel-shaped EML DAG (6+3 nodes, K<=kmax roots, grid constants, macro atoms for p<=4), Gaussian vs lognormal chosen by evidence,
constants freed only in a post-hoc refit of the top-6 structures. Recovery = MAP structure refit (constants free) to the noiseless target within each
suite's own tolerance, no refit term ~0 (same criterion as the specialised pipelines). Run: `./par.sh SUITE` (4 shards), results in results/unified_*.jsonl.

## Task 1: sanity (must-pass): 80/80
Linear p=3/5/10 sparse/dense, x~N(0,1) (negative values), and power laws (1 and 2 inputs), 10 seeds. Every run has no spurious term; asserts in bench_unified.py.
Linear comes out as `x1 + x2 + ...` under the Gaussian family, power laws under lognormal.
What was wrong: nothing in the model. The check compared term *sets*, and in 2 of 10 two-input power-law runs the model returned the sparser
`ln(x2/x1^3)` (= -2 x (1.5 ln x1 - 0.5 ln x2)), which is exactly the truth. The check is now function-level (refit equals truth, no more terms than the truth).

## Results
| suite | ours | specialised baseline |
|---|---|---|
| sanity | 80/80 | – |
| classic (40 eq x 6 runs) | **110/240** | macro grammar 211, pure-EML wide 125, SINDy 46, SINDy-PI 32, gplearn 31 |
| wide (18 targets x 6) | **76/108** | enumeration 92/108, gplearn 40 |
| autofe (10 truths x 3 seeds, p=5, N=1000, SNR 10; autofe branch's simulator) | 18/30 | – (see autofe branch) |
| single (bench.py, 19 targets) | 7/19 | – |
| ODE right-hand sides (5 systems, 8 equations) | 8/8 | – |
| deep (8 targets) | 3/8 | – |

Per equation: figures/unified_recovery.png.

## Failures and reasons
- **Constants are on a grid inside the chain** (1, 2, 3, .5, 1/3, 1.5, .2, 5); free constants appear only in the post-hoc refit of the 6 best visited structures.
  Anything needing a non-grid constant inside the structure is never proposed well: allometric 3.4 M^0.75, Arrhenius, Gaussian, half-life, logistic,
  Gompertz, Hill n=3, Monod, Michaelis-Menten (0/6 each). Pure-EML wide and the macro grammar fit constants during search and win there.
- **No log link with additive noise.** "lognormal" means log y with log-normal noise. Classic data has additive noise, so evidence prefers Gaussian
  (allometric: logZ gaussian -466 vs lognormal -560), and then `exp(c ln x)` has no grid representation. Not fixed.
- **Trig inside a ratio / sums of exponentials** (oscillator, damped, Bateman, Planck, relativistic): chain finds a numerical approximation
  (e.g. `ln(exp(cos x1) + c)`) or a cancelling pair, which the recovery check rejects. Michaelis-Menten once matched to 3e-9 only via a huge-constant limit (`ln(x+c)` with c -> inf); rejected.
- **single suite**: deeper T4/T5 trees (7-13 nodes) are beyond the 9-node graph; the sampler returns `ln(x)+x`-type shortcuts.
- autofe (autofe-branch sim, control and poisson-size included): 0/3 each for `lin+exp`, `single-exp` (2 exp(0.8 x1): non-grid constant), `single-exp-sat`, `poisson-size` (3-5 term shortcuts, refit error 25-33%); control (correlated skewed design, linear truth) 3/3, gravity 3/3.
  The first autofe run used a 7-truth stub simulator of mine (17/21); it is replaced by the autofe branch's `autofe.py` / `bench_autofe.py` (unedited). Also fixed: Poisson pilot mean was a scalar (crashed).
- Lean (extract_lean.py on every exported model): see below.

## Lean certification
Every recovered model is exported to results/graph_models/*.json (re-export: `REEXPORT=SUITE OUTSUF=_reexport ./par.sh SUITE`, seeded so identical runs; rows in results/unified_*_reexport.jsonl).
Constants are now snapped to the simplest rational inside the 95% Laplace interval of the noisy-data refit (`laplace_snap` / `rat` in bench_unified.py: J'J of the structure + coefficients, s2 = SSE/(N-k), `limit_denominator` bound 1..2000).
- **Before (float constants from the noiseless refit): 117/198 certified; 77 of 81 failures had unsnapped 12-digit decimals.**
- **After snapping: 151/197 certified, 0 floats left in any exported model. After generator fixes: 187/197. After side conditions: 197/197.**
  (Poisson models are not Laplace-snapped; none were recovered.) 
- **Generator fixes (extract_lean.py, 4 small edits; no sorry, no new axioms): 151 -> 187/197.** Causes of the 46 failures:
  (1) printer precedence, `Real.log x 0` / `Real.sqrt x 0` instead of `Real.log (x 0)` (20 files: every ln/sqrt target);
  (2) `eml_close` run on a goal `simp` had already closed -> `all_goals eml_close` (9);
  (3) `log(a/b)` not split, which the closer cannot prove -> `sp.expand_log` on the target equation (12, incl. Henderson-Hasselbalch);
  (4) exporter bug in bench_unified.to_lean_json: `nsimplify` rewrote rational multiples of E as products of prime powers (2: Kepler, Lineweaver-Burk) -> `expand`.
- **Side conditions ("assume"): 187 -> 197/197.** Doppler `x0 x2/(x2 - x1)` (5) and Nernst `x0 (ln x1 - ln x2)` (5) equal their graphs only where the graph's log arguments are positive.
  The JSON now has an optional `"assume"` list (sympy exprs, each meaning `0 < expr`); the theorem takes them as hypotheses `c0 c1 ...`, and `eml_pos` (Extract.lean: positivity, else `c_i` up to `ring`) discharges them.
  Source of the conditions: not hand-written; extract_lean.build collects every node log-argument not provably positive from the domain, and bench_unified.export validates each on the simulator's
  sampling box (the training inputs and the 2000-point noiseless grid drawn from the box in bench_classic.T / bench_wide.T) and records `assume_holds_on_box`.
  **5 of the 10 hold on the whole box; 5 do not** (Doppler 5%-noise seeds 0 and 1, Nernst 1% seed 2, 5% seeds 0 and 2): the snapped graph is undefined on part of the box, so those certificates are true but cover only a sub-domain. Reported, not hidden.
- Caveat: a snapped model is the simplest rational equation consistent with the *noisy* data, e.g. `5*x0/7` where the truth is a random real; the certificate is that the graph equals that equation, not that it equals the truth.
- single and ode lose models where sin / cos / non-exp-log functions appear (`to_lean_json` returns None).

## Verdict
No. As implemented, the single graph model does **not** beat the specialised pipelines: 110/240 vs 211/240 (macro grammar) and 125/240 (pure-EML wide) on classic,
76/108 vs 92/108 (enumeration) on wide. It wins only on what the others do not cover (sanity linear/GLM cases, p=5 autofe 17/21, ODE right-hand sides 8/8).
The gap is explained by the constants-on-a-grid design and missing log-link family above, not by the graph prior; fixing those is the next step.
Fixes required are in graph_eml.py (continuous constants marginalised, family set per run); I did not make them in this session.

## Lean export of graph-v2 (origin/graph-v2 @ fa6b1a6: results/v2_classic.jsonl, v2_wide.jsonl)
`python v2_to_lean.py v2_classic.jsonl v2_wide.jsonl` (converter, 30 lines; exporter and schema unchanged): v2 rows carry only the sympy `equation` and Laplace `refit` est/se, so each Float is matched to
its estimate (or to exp(estimate) for the log-link prefactor), snapped to the simplest rational inside the 95% interval, compiled with `to_lean_json`, `assume` conditions added and checked on the simulator box (same code as above).
- **Recovered 298 (classic 205/240, wide 93/108) -> exported 262 -> certified 262/262.** 0 floats left. 11 models carry `assume` conditions; all hold on the whole sampling box (unlike v1's 5/10).
- (superseded below: 30 of these 36 are now exported and certified.) **Not exported: 36 recovered rows** whose equation contains sin / cos (Snell, projectile, sin x, oscillator, damped oscillator: 6 each in classic; sin x: 6 in wide). `to_lean_json` has no encoding of sin/cos as eml nodes, so they are not expressed, not failed proofs.
- Failure causes found on the way (all in the shared generator, fixed): `Complex.ofReal_exp` turned the real prefactor `exp(r)` (log-link models: `b = exp(a)`) into `cexp (r)` with an uncast rational, leaving `(cexp (r)).re = Real.exp r` and `.im = 0`
  unsolved, in both `eml_ok` and the proof's simp -> `-Complex.ofReal_exp` in both (first v2 run: 173/256; 83 failures, all this). Also: file names must not contain '.', and `x*y` / `x/y` collide after sanitising (names now carry an index).
- v1 regression after these edits: still 197/197.

### sin / cos in pure complex EML: 36/36 certified, v2 298/298 (v1 still 197/197)
Encoding (bench_unified.to_lean_json): `cos u = (e^{iu} + e^{-iu})/2`, `sin u = (e^{iu} - e^{-iu})/(2i)`, with `e^{w} = eml(w, 1)`, i.e. i enters only as a complex slot weight (the schema already had complex weights).
A top-level term `cst * R * trig(u)` costs ONE node: `Re(cst' * exp(i u + ln R))`, `cst' = cst` for cos, `-i cst` for sin (`ln R` = e - eml(1, R) nodes). Nested trig (inside a log/power) uses the two-node exact value.
Lean (shared generator, 3 additions): `eml_one_re/_im` lemmas (`eml 1 (x:R)` has re `e - log x`, im 0), the complex proof now runs `ring_nf`, those lemmas with `eml_pos` as discharger, `eml_close`, `simp`;
and `eml_pos_hyp`, extended per file by one `macro_rules` per side condition (the global macro with fixed names c0..c7 logged unknown-identifier errors inside simp's discharger; `ring` must be `ring1`, since `ring` falls back to `ring_nf` and "succeeds").
- Certified (30): sin x (classic 6, wide 6), oscillator `x1 cos(1.5 x2)` (6), damped `exp(-0.3 t) cos(2 t)` (6), projectile `x1^2 sin(2 x2)/x3` (6: one trig factor, the rest positive).
- **Snell `x1 sin(x2)/sin(x3)` (6): now certified too -> v2 298/298, v1 197/197.** What it took (about an hour): (a) the `assume` collector now also runs on complex-weight graphs, simplifying each log argument with `expand_complex` and keeping it when it is a real expression
  (`sin x2`, `1/sin x2`, `sin x1`; all hold on the sampling box); (b) lemmas `sin_cast` (`Complex.sin ↑x = ↑(Real.sin x)`), `sin_slot1/2` (the slot value in simp normal form), `cexp_one_cast`, `eml_one_ofReal`,
  `eml_one_cexp`, `eml_one_cexp_neg` (`eml 1 (cexp (-↑r)) = ↑(e + r)`); (c) the proof tail runs the lemma-simp / `eml_close` / `simp` round twice, since `ring_nf` inside `eml_close` exposes the `cexp (-↑(log (sin x)))` form only after the first round
  (and `-Complex.ofReal_exp -Complex.ofReal_sin` to stop simp looping against the new cast lemmas).

## Lean export of the graph-v2 rerun (origin/graph-v2 @ 19b5e75, code fbadc8b)
`python v2_to_lean.py v2_classic.jsonl v2_wide.jsonl v2_autofe.jsonl v2_single.jsonl v2_ode.jsonl` then `python extract_lean.py results/graph_models_v2`; report results/extract_lean_v2.json.
The rerun's classic rows have no `equation` field (only `key` + `refit`): `v2_to_lean.from_key` rebuilds the mean from the printed key (`exp:` prefix = exp top, roots joined by ` + `, `c*` / `(c + ..)` constants read in text order from `refit.est = [a, b_1..b_K, constants]`),
trying root permutations and accepting a rebuild only if it matches the noiseless grid to 5% of max |f|. All 212 recovered classic rows rebuilt. Data for the box check comes from each suite's own simulator.

| suite | recovered | exported | certified |
|---|---|---|---|
| classic | 212/240 | 212 | **211** |
| wide | 95/108 | 95 | **94** |
| autofe | 18/21 | 18 | **18** |
| single | 9/19 | 9 | **9** |
| ode | 8/8 | 8 | **8** |
| total | 342 | 342 | **340/342** |

20 models carry `assume` conditions; 17 hold on the whole sampling box, 3 do not (certificate covers a sub-domain). Not exported: sanity, linreg, odd, poisson, gap rows (no equation / no simulator wired in; not attempted).
**Failures: none after the follow-up -> 342/342 (v1 197/197 rerun).** The two relativistic failures (`x0/sqrt(1 - x1^2/x2^2)`: recorded condition `0 < 1 - x1^2/x2^2`, proof goal `2 ln x1 - 2 ln x2 < 0`) needed log monotonicity:
`log_lt_of_sq_div` (0 < a, 0 < b, 0 < 1 - a^2/b^2 -> ln a < ln b, via `Real.log_lt_log`) in Extract.lean, and `extract_lean.py` adds a `linarith [log_lt_of_sq_div ..]` rule to `eml_pos_hyp` for every condition of the form `1 - x_j^2/x_k^2`. No sorry.
`v2_to_lean.from_key` (rebuild of the classic mean from key + refit est) is kept and checked against the noiseless grid at 5% of max |f| (a rebuild that misses is not exported). bench_unified.py is not touched for this (graph-v2 owns its copy).
