# SISSO++ / pysindy / autofeat grid cells (`grid.py`)
Rows: `results/grid_{sissopp,sindy,autofeat}_SUITE.jsonl`. Earlier setups: `*_bic.jsonl` (SISSO++ without sin/cos, BIC, 3.5 GB),
`*_fixedlib.jsonl` (SINDy/autofeat at degree 3 / 2 steps, 3.5 GB, equations cut at 400 characters), `*_rung2.jsonl` (SISSO++ before the rung rule).

## Common
- Time: 120 s (srbench 600 s) x host factor 1.179 on the fit; `secs` = `secs_raw` / factor. 1 thread. Memory 8 GB address space (the v2 audit reports 4.5 GB for v2).
- `exact`: the suite's own check. classic uses the lenient old scorer; `exact_strict` adds the dead-constant test.
- `heldout`: RMSE of the returned formula (not refitted) on the noiseless held-out set / sd of that target.

## Settings that are NOT package defaults
- SISSO++: ops add sub mult div sq sqrt exp log inv sin cos (no cube); n_dim 3; SIS size 10 (1 input), 20 (some input <= 0), else 100,
  capped at available features // 3 (each dimension takes fresh ones); dimension by 5-fold CV, one-standard-error rule (BIC pick in `*_bic` columns).
  CV runs after the time limit of the main fit (`secs_cv`, limit 5x), which favours SISSO++.
- SISSO++ max_rung 2, then 1, then 0, only on oom / timeout (`setting`; null = 2).
- SINDy: polynomial degree 3, then 2, 1 on oom / timeout (`setting`). autofeat: feateng_steps 2, then 1, 0.

## Caveats
- linreg exact = support only. SISSO++ gets 14/60 with tied coefficients (features such as x_a - x_b).
- autofeat is not deterministic: rerunning a row changes formula and maxerr slightly; no verdict changed in 622 reruns.
- With sin/cos SISSO++ lost recoveries on fair_term (16 -> 12).
