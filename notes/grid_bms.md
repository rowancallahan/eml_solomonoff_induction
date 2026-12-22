# BMS cells of the baseline grid (branch grid-bms-a)
Driver `grid_bms.py` (existing adapters), rows `results/grid_bms_<suite>.jsonl`, 1 thread, 4 processes (linreg: 1).
Budget 120 s x host factor 1.75 = 210 s, hard kill 315 s (`results/grid_host_grid-bms-a.jsonl`). `*_raw120.jsonl`: the earlier 120 s rows.

| suite | exact / runs |
|---|---|
| classic | 171/240 |
| poisson (Gaussian likelihood; BMS has no Poisson) | 5/48 |
| odd | 11/16 |
| autofe | 9/21 |
| wide | 85/108 |
| linreg p = 1000 (120 s, host factor not applied) | 0/20, all out of memory (> 13 GB per fit, 15 GB host) |

No timeouts. The other 40 linreg BMS rows come from another host and are not rescaled.
