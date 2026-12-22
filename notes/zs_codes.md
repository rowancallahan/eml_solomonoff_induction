# Trial: Zellner-Siow evidence + exact constant codes (branch zs-codes)

Branch `zs-codes` from `graph-v2` (code of merge commit fbadc8b). Nothing here is merged into `graph-v2`.
Change (`graph_eml.py`, flags `ZS = True`, `CONSTS = "exact"` at the top; `codes.py` copied from branch `codes`):
- Evidence: the fixed g = N in `Model.lev` is replaced by the Zellner-Siow mixture g ~ InvGamma(1/2, N/2), by quadrature over log g (the calibration branch's version). Poisson is unchanged.
- Constants: after the fit every free constant is snapped to its best `codes.py` codeword given its Laplace sd, a and b are refitted at the snapped values, the rank check is repeated there, and the codeword bits are paid instead of 1/2 log2 N per constant. The free / rational flag and the rational polish are off.
- Fast scores for proposals still use g = N.

Headline line count: `graph_eml.py` 412 + `bench_unified.py` 99 = 511, plus `codes.py` 72 = **583** (graph-v2: 500). Over the 500-line budget.

## Result against graph-v2 (fbadc8b), same data and seeds, generating noise

| suite | graph-v2 | zs-codes | gained / lost | median s |
|---|---|---|---|---|
| sanity | 80/80 | **79/80** | 0 / 1 | 9.1 -> 13.1 |
| classic | 212/240 | 212/240 | 4 / 4 | 20.4 -> 17.4 |
| wide | 95/108 | 96/108 | 3 / 2 | 19.8 -> 18.3 |
| linreg | 51/60 | 50/60 | 0 / 1 | 2.9 -> 2.8 |
| autofe (21-run stub) | 18/21 | 18/21 | 0 / 0 | 19.8 -> 17.7 |
| single | 9/19 | 8/19 | 0 / 1 | 10.6 -> 14.5 |
| ode | 8/8 | 8/8 | 0 / 0 | 5.9 -> 7.7 |
| odd-term | 15/16 | 15/16 | 0 / 0 | 38.5 -> 48.5 |
| poisson | 18/48 | 19/48 | 2 / 1 | 21.1 -> 21.5 |

Calibration on classic (240 runs; reported MAP mass against recovery, the calibration branch's bins):

| | Brier | ECE | reliability: mean mass -> recovered (runs) |
|---|---|---|---|
| graph-v2 | 0.138 | 0.173 | 0.13->0.00 (1), 0.30->0.62 (8), 0.49->0.89 (47), 0.69->0.90 (48), 0.89->0.67 (39), 0.98->0.99 (97) |
| zs-codes | 0.115 | 0.098 | 0.33->0.57 (7), 0.50->0.78 (27), 0.69->0.90 (29), 0.88->0.86 (49), 0.99->0.93 (128) |

Other: 90% coverage of constants 0.958 -> 0.949 (classic), 0.971 -> 0.962 (wide), 0.887 -> 0.888 (sanity). Chains agree 0.65 -> 0.68 (classic), 0.64 -> 0.67 (wide). With the domain rule classic is 209 -> 212.

## Verdict

- Recovery is a wash: 506 -> 505 over the nine suites (9 runs gained, 10 lost).
- Calibration of the reported mass improves on classic (Brier 0.138 -> 0.115, ECE 0.173 -> 0.098). The top bin is now over-confident (0.99 reported, 0.93 recovered, 128 runs), as the calibration branch found.
- **The must-pass sanity suite loses one run**: dense linear p = 3, seed 5 returns `add(x1, x2) + x3`. The two true coefficients are -1.505 and -1.564. Under Zellner-Siow the merged graph leads the truth by 0.03 nats; under g = N the truth led by 0.62. A tie decided by the lighter per-coefficient charge, not a search miss.
- Classic flips: gained Hill n=3 (2 runs) and Haldane (2 runs, at 1% noise); lost competitive inhibition (2), relativistic (1), logistic (1).
- Exact codes snap constants to their true values where they are short, e.g. Michaelis-Menten returns c = 0.5 and c = 2 exactly.
- It costs 83 lines over budget and is not faster.

## Four variants on the surrogate loop (flags `EML_ZS`, `EML_CONSTS`, `EML_MERGED`; rows `results/zsvar_*.jsonl`)

Sanity (80), 60 classic runs, 40 random-truth DEV draws, and the 3 Poisson p = 50 runs that graph-v2 lost. "Merged" = the reported mass adds the snapped and free forms of the MAP structure (reporting only, in `fit1`). Brier / ECE / top bin are on the 60 classic runs.

| variant | sanity | classic-60 | Brier | ECE | top bin: mass -> recovered (runs) | rand-40 strict | numeric | timeouts | Poisson p=50 | median s classic / rand |
|---|---|---|---|---|---|---|---|---|---|---|
| graph-v2 fbadc8b (state mass) | 80/80 | 58/60 | 0.074 | 0.170 | 0.98 -> 1.00 (24) | 12/40 | 19 | 10 | 0/3 | 15.8 / 36.6 |
| merged mass only | 80/80 | 58/60 | 0.063 | 0.147 | 0.98 -> 1.00 (26) | 12/40 | 19 | 10 | 0/3 | 14.4 / 15.3 |
| merged + Zellner-Siow | 79/80 | 59/60 | 0.040 | 0.085 | 0.98 -> 0.97 (37) | 14/40 | 20 | 10 | 0/3 | 13.9 / 14.4 |
| merged + exact codes | 80/80 | 57/60 | 0.068 | 0.167 | 0.98 -> 1.00 (23) | 10/40 | 18 | 6 | 0/3 | 18.4 / 18.4 |
| merged + ZS + codes | 79/80 | 58/60 | 0.026 | 0.085 | 0.99 -> 1.00 (28) | 12/40 | 21 | 6 | 0/3 | 15.9 / 17.5 |

- Merged mass alone changes no answer and improves calibration a little (Brier 0.074 -> 0.063).
- Zellner-Siow is where the calibration gain comes from (Brier 0.040, ECE 0.085) and it is the only variant that gains recovery here (+1 classic, +2 random draws). It is also what loses the sanity run (the 0.03-nat tie above).
- Exact codes alone lose recovery (classic 57, random 10) and do not improve calibration. They cut random-draw timeouts from 10 to 6.
- No variant recovers the three Poisson runs: those are misses of the `fast` driver's first phase, which none of these changes touch.
- The graph-v2 baseline's random-draw times are from the rand-bench branch's own run on another machine; compare the variants with each other, not with that row.
- Promoted to the full suites: merged + Zellner-Siow (rows `results/zsm_*.jsonl`).

## Merged mass + Zellner-Siow on the full suites (final; rejected) (`results/zsm_*.jsonl`, `EML_ZS=1 EML_CONSTS=bic`)

| suite | graph-v2 | merged + ZS | gained / lost | median s |
|---|---|---|---|---|
| sanity | 80/80 | 79/80 | 0 / 1 | 9.1 -> 9.1 |
| classic | 212/240 | 213/240 | 3 / 2 | 20.4 -> 17.6 |
| wide | 95/108 | 93/108 | 1 / 3 | 19.8 -> 18.1 |
| linreg | 51/60 | 50/60 | 0 / 1 | 2.9 -> 3.3 |
| autofe (stub) | 18/21 | 18/21 | 0 / 0 | 19.8 -> 20.9 |
| single | 9/19 | 8/19 | 0 / 1 | 10.6 -> 13.9 |
| ode | 8/8 | 8/8 | 0 / 0 | 5.9 -> 5.2 |
| odd-term | 15/16 | 14/16 | 1 / 2 | 38.5 -> 32.9 |
| poisson | 18/48 | 18/48 | 0 / 0 | 21.1 -> 16.6 |

- **506 -> 501 over the nine suites (5 gained, 10 lost).** The surrogate loop's small recovery gain does not hold on the full suites.
- Classic: 213/240, with the first Bateman recovery (two exponentials, 1% noise) and gains on Hill n=3 and Haldane; losses on relativistic and logistic. Calibration on classic with the merged mass: Brier 0.101, ECE 0.090, bins 0.29->0.25 (4), 0.52->0.71 (14), 0.68->0.96 (27), 0.89->0.83 (53), 0.99->0.93 (142). graph-v2 with state mass: Brier 0.138, ECE 0.173. The top bin is over-confident under Zellner-Siow.
- 90% constant coverage: classic 0.958 -> 0.962, wide 0.971 -> 0.965, sanity 0.887 -> 0.888.
- Exact codes are dropped: they lose recovery and do not help calibration (table above).

## Final: paired comparison on fresh DEV draws (`results/zspair_{merged,rescore}.jsonl`)

Merged mass at g = N against merged mass + Zellner-Siow used only to rescore (search at g = N, every scored state rescored with the ZS evidence, `EML_RESCORE=1`; Poisson fits are not rescored). Same 160 draws for both: sim_rand seeds 1,000-1,109 and rand_classic 61,000-61,049, `bench_rand.py` from `rand-bench-2` (plus MAP mass in the row), 300 s and 4.5 GB per draw, 4 workers. Zellner-Siow inside the search was not run here: the full suites above already reject it (506 -> 501).

| | strict | numeric | timeout | crash | Brier | ECE | top bin (n) | median s |
|---|---|---|---|---|---|---|---|---|
| merged, g = N (all 160) | 66 | 74 | 23 | 9 | 0.246 | 0.199 | 0.98 -> 0.76 (29) | 20 |
| + ZS rescore (all 160) | 63 | 72 | 21 | 10 | 0.253 | 0.252 | 0.99 -> 0.82 (34) | 18 |
| merged, sim_rand (110) | 48 | 55 | 16 | 9 | 0.214 | 0.179 | 0.98 -> 0.82 (22) | 17 |
| + ZS rescore, sim_rand | 46 | 54 | 15 | 10 | 0.214 | 0.211 | 0.99 -> 0.88 (26) | 17 |
| merged, rand_classic (50) | 18 | 19 | 7 | 0 | 0.311 | 0.274 | 0.98 -> 0.57 (7) | 24 |
| + ZS rescore, rand_classic | 17 | 18 | 6 | 0 | 0.329 | 0.332 | 0.99 -> 0.62 (8) | 25 |

- Paired, strict: **0 gained, 3 lost** (rand 1010 `add(x1,x3)+x2` for a 3-term linear truth; rand 1068 `ln(c+x3)` for `1/x3`; classic 61039 an extra root). Numeric: 0 gained, 2 lost. All three are changes of the MAP, not timeouts. Same MAP on 119 of the 128 draws both finished.
- Calibration (MAP mass against strict recovery, finished draws only): Brier 0.246 -> 0.253, ECE 0.199 -> 0.252. Rescoring makes it worse, not better. Against numeric recovery: Brier 0.235 -> 0.235, ECE 0.137 -> 0.183.
- Cost: 4 lines in `bench_unified.py` plus the ZS branch of `lev` in `graph_eml.py`; time unchanged.
- **Zellner-Siow is closed in both forms; merged mass at g = N stands.** The calibration gain seen on the classic suite and the 100-run surrogate does not appear on fresh draws.
- Both arms are over-confident on fresh draws: the top bin reports 0.98 and recovers 0.76 (0.57 on rand_classic, n = 7). That is a property of the g = N model, not of this trial.
- 9-10 crashes per arm are all p >= 50: the `deep` move's table exceeds the 4.5 GB cap. 21-23 timeouts at 300 s. Two draws changed status between arms (load, not the model).

## Confident misses on the fresh draws (saved rows of the merged arm, no refits)

13 of the 47 finished draws with mass > 0.9 are not strict recoveries.

| cause | count | draws |
|---|---|---|
| noise misspecified (hetero1 5, t3 3, hetero-f 2, nb2 1), MAP numerically wrong | 10 | classic 61008, 61009, 61016, 61019, 61049; rand 1023, 1050, 1051, 1052, 1093 |
| noise misspecified, scorer miss (numeric within 1%, not strict) | 1 | rand 1072: `ln(x2)` in place of a Hill term |
| noise well specified, MAP numerically wrong | 2 | rand 1017 (normal, N = 50, p = 50, Hill term dropped); classic 61037 (Poisson, kinetic law) |

- 11 of 13 have misspecified noise. In 7 of the 13 the MAP is the truth with a weak nonlinear term dropped or replaced by nothing (61009, 61019, 61049, 1051, 1052, 1017, 1093 is the empty model).
- **Search miss against score loss cannot be separated from the rows**: they hold the MAP's log posterior but not the truth's. That needs the truth scored on each of the 13 draws (one fit each, no search).
- Calibration by noise specification (MAP mass against strict):

| | n | recovered | Brier | ECE | top two bins |
|---|---|---|---|---|---|
| well specified (normal, lognormal, Poisson) | 56 | 39 | 0.167 | 0.100 | 0.90 -> 0.85 (13), 0.98 -> 0.94 (16) |
| misspecified (hetero, t3, nb, gamma) | 72 | 27 | 0.308 | 0.306 | 0.90 -> 0.53 (19), 0.98 -> 0.54 (13) |
| all | 128 | 66 | 0.246 | 0.199 | 0.90 -> 0.66 (32), 0.98 -> 0.76 (29) |

- Well specified against numeric recovery: Brier 0.163, ECE 0.056. The over-confidence on fresh draws is mostly a noise-model problem; the 0.5 bin is still poor when well specified (0.52 -> 0.25, n = 12).

## Surrogate loop of the all-in version (run first)

sanity 79/80 (above); 60 classic runs (SHARD 0-3 of 16): 58 vs 58; 40 random-truth DEV draws (`bench_rand.py` from branch `rand-bench`, seeds 0-33, 35-39, 41, 300 s and 4.5 GB per draw): strict 12 vs 12, numeric 21 vs 19, timeouts 6 vs 10, median extrapolation R2 0.979 vs 0.970 on the 30 draws both finished. Rows: `results/zs_surr_*.jsonl`.

## Not done

- **The VAL run (rand 900,000-900,199, classic 900,000-900,099) was not run**: `bench_rand.py` on `rand-bench` asserts `seed < 10^5`, so those seeds are rejected by the harness I have.
- mixcheck / kernelcheck were not rerun on this branch (check13 and the Kraft check pass). Prediction-interval coverage and BMA intervals were not implemented.
- A first version crashed with a singular matrix when snapping made a design rank-deficient; fixed by repeating the rank check at the snapped constants.

Rows: `results/zs_*.jsonl` (graph-v2 baseline: `results/v2_*.jsonl`).
