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

## Surrogate loop (run first)

sanity 79/80 (above); 60 classic runs (SHARD 0-3 of 16): 58 vs 58; 40 random-truth DEV draws (`bench_rand.py` from branch `rand-bench`, seeds 0-33, 35-39, 41, 300 s and 4.5 GB per draw): strict 12 vs 12, numeric 21 vs 19, timeouts 6 vs 10, median extrapolation R2 0.979 vs 0.970 on the 30 draws both finished. Rows: `results/zs_surr_*.jsonl`.

## Not done

- **The VAL run (rand 900,000-900,199, classic 900,000-900,099) was not run**: `bench_rand.py` on `rand-bench` asserts `seed < 10^5`, so those seeds are rejected by the harness I have.
- mixcheck / kernelcheck were not rerun on this branch (check13 and the Kraft check pass). Prediction-interval coverage and BMA intervals were not implemented.
- A first version crashed with a singular matrix when snapping made a design rank-deficient; fixed by repeating the rank check at the snapped constants.

Rows: `results/zs_*.jsonl` (graph-v2 baseline: `results/v2_*.jsonl`).
