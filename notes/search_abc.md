# Wider look and open gate on speed 0de6748 (branch prior-mix)

Arms: **A** = 0de6748. **B** = A + look: the screen over all pairs of inputs tries x_i u(x_j) and u(x_j) for every unary node u, not only x_i x_j (`notes/patches/look.patch`, +3 lines net). **C** = B + open gate: the full run always starts (`notes/patches/open_gate.patch`, -2 net). Prior and evidence unchanged.
sim_rand seeds 3,000-3,119, family = seed mod 6; budget 300 s x host factor (1.39 for p <= 13, 1.51 for p >= 50) per draw for all fits, 8 GB; the arms of a draw run back to back. err = mean capped relative squared error (1 = median of y; in range and extrapolation averaged). Rows `results/search_abc.jsonl`, report `python arms_report.py results/search_abc.jsonl A B C`.

**Rule, fixed before the run:** a piece goes in if err falls by at least 5% against the arm before it and recovery falls by at most 2 of 120.

| step | err | recovery | rule |
|---|---|---|---|
| B vs A (look) | +0.3% [-4.1%, +5.4%] | 42 -> 35 | **fails both** |
| C vs B (open gate, on top of the look) | -8.5% [-14.2%, -3.5%] | 35 -> 44 | passes |
| C vs A (both; not one of the two fixed comparisons) | -8.3% [-14.0%, -3.2%] | 42 -> 44 (+4 -2) | would pass |

- **The look alone does harm, through the gate.** It hands the shallow phase decent stand-ins such as x sin(x) for sin(c x); nothing deeper then beats them by 3 nats, so the full run starts less often (52 instead of 62 draws). All 7 lost recoveries are at p >= 50.
- **Much of C's gain over B repairs B's damage**, so C vs B overstates what the open gate is worth. The clean question is the open gate WITHOUT the look (arm D, on the same draws under the same rule): running, not in this note yet.
- The effect is at p >= 50 (C vs A -15.8%); at p <= 13 it is -3.0% with an interval that includes 0.
- pumadyn32nh is found with the look (notes/search_gate.md follow-up); that one data set did not predict the average draw.
- Time per draw: mean 90 / 79 / 111 s, median 18 / 14 / 50 s. Purely linear truths (sparse_lin): median 7 / 7 / 20 s, C gives the same answers as B there.
- Every run gave an answer. Six families, simulated data only.

**all** (n = 120)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.3299 | 0.2978 | 0.3619 | 0.3833 | 42 | 33.9417 | 90 (median 18) | 62 | 0 |
| B | 0.3309 | 0.2834 | 0.3783 | 0.3907 | 35 | 34.6417 | 79 (median 14) | 52 | 0 |
| C | 0.3026 | 0.2815 | 0.3237 | 0.3615 | 44 | 34.5000 | 111 (median 50) | 120 | 0 |
- B vs A: err +0.3% [-4.1%, +5.4%]; lower on 11, higher on 11 (by > .001); mae +1.9%; recovery +0 -7
- C vs B: err -8.5% [-14.2%, -3.5%]; lower on 14, higher on 7 (by > .001); mae -7.5%; recovery +9 -0

**law** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.3747 | 0.3624 | 0.3871 | 0.4132 | 7 | 23.5000 | 98 (median 18) | 12 | 0 |
| B | 0.3605 | 0.3339 | 0.3871 | 0.4122 | 7 | 22.3000 | 96 (median 17) | 12 | 0 |
| C | 0.3606 | 0.3431 | 0.3780 | 0.4119 | 7 | 22.6000 | 103 (median 26) | 20 | 0 |
- B vs A: err -3.8% [-10.5%, +0.0%]; lower on 1, higher on 0 (by > .001); mae -0.2%; recovery +0 -0
- C vs B: err +0.0% [-12.0%, +12.5%]; lower on 1, higher on 3 (by > .001); mae -0.1%; recovery +0 -0

**lin_odd** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.3767 | 0.3681 | 0.3852 | 0.4375 | 4 | 41.7000 | 77 (median 21) | 10 | 0 |
| B | 0.3543 | 0.3224 | 0.3863 | 0.4137 | 3 | 45.8000 | 74 (median 13) | 7 | 0 |
| C | 0.2900 | 0.3084 | 0.2717 | 0.3443 | 6 | 45.2500 | 102 (median 67) | 20 | 0 |
- B vs A: err -5.9% [-17.3%, +3.8%]; lower on 3, higher on 1 (by > .001); mae -5.4%; recovery +0 -1
- C vs B: err -18.1% [-40.8%, -1.7%]; lower on 3, higher on 1 (by > .001); mae -16.8%; recovery +3 -0

**mult_log** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.3811 | 0.2943 | 0.4679 | 0.4375 | 8 | 23.8500 | 116 (median 48) | 13 | 0 |
| B | 0.3708 | 0.2958 | 0.4458 | 0.4424 | 6 | 26.3500 | 75 (median 14) | 9 | 0 |
| C | 0.3475 | 0.2951 | 0.3999 | 0.4283 | 7 | 26.7500 | 129 (median 88) | 20 | 0 |
- B vs A: err -2.7% [-7.4%, +0.1%]; lower on 3, higher on 1 (by > .001); mae +1.1%; recovery +0 -2
- C vs B: err -6.3% [-17.5%, +0.4%]; lower on 2, higher on 2 (by > .001); mae -3.2%; recovery +1 -0

**periodic** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.1911 | 0.1218 | 0.2604 | 0.2438 | 10 | 34.2500 | 96 (median 27) | 16 | 0 |
| B | 0.2613 | 0.1185 | 0.4040 | 0.3188 | 6 | 30.9000 | 70 (median 15) | 12 | 0 |
| C | 0.1919 | 0.1136 | 0.2703 | 0.2356 | 11 | 30.0500 | 104 (median 34) | 20 | 0 |
- B vs A: err +36.7% [+7.1%, +114.5%]; lower on 1, higher on 6 (by > .001); mae +30.7%; recovery +0 -4
- C vs B: err -26.5% [-53.6%, -7.1%]; lower on 6, higher on 0 (by > .001); mae -26.1%; recovery +5 -0

**rational** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.4270 | 0.4185 | 0.4356 | 0.4917 | 0 | 47.7000 | 112 (median 38) | 9 | 0 |
| B | 0.4051 | 0.3989 | 0.4113 | 0.4778 | 0 | 44.2000 | 118 (median 44) | 10 | 0 |
| C | 0.3926 | 0.3978 | 0.3874 | 0.4696 | 0 | 44.1500 | 154 (median 103) | 20 | 0 |
- B vs A: err -5.1% [-14.8%, +4.5%]; lower on 3, higher on 1 (by > .001); mae -2.8%; recovery +0 -0
- C vs B: err -3.1% [-8.2%, +0.4%]; lower on 2, higher on 1 (by > .001); mae -1.7%; recovery +0 -0

**sparse_lin** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.2285 | 0.2219 | 0.2350 | 0.2761 | 13 | 32.6500 | 40 (median 7) | 2 | 0 |
| B | 0.2331 | 0.2311 | 0.2350 | 0.2791 | 13 | 38.3000 | 44 (median 7) | 2 | 0 |
| C | 0.2331 | 0.2311 | 0.2350 | 0.2791 | 13 | 38.2000 | 74 (median 20) | 20 | 0 |
- B vs A: err +2.0% [+0.0%, +5.3%]; lower on 0, higher on 2 (by > .001); mae +1.1%; recovery +0 -0
- C vs B: err +0.0% [+0.0%, +0.0%]; lower on 0, higher on 0 (by > .001); mae +0.0%; recovery +0 -0

**random, p <= 13** (n = 73)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.3193 | 0.2848 | 0.3537 | 0.3790 | 23 | 22.5479 | 82 (median 18) | 38 | 0 |
| B | 0.3191 | 0.2776 | 0.3607 | 0.3818 | 23 | 22.2603 | 82 (median 17) | 38 | 0 |
| C | 0.3098 | 0.2793 | 0.3403 | 0.3739 | 24 | 22.7808 | 86 (median 20) | 73 | 0 |
- B vs A: err -0.0% [-2.7%, +2.7%]; lower on 1, higher on 4 (by > .001); mae +0.7%; recovery +0 -0
- C vs B: err -2.9% [-8.1%, +1.7%]; lower on 5, higher on 4 (by > .001); mae -2.1%; recovery +1 -0

**random, p >= 50** (n = 47)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.3463 | 0.3180 | 0.3745 | 0.3900 | 19 | 51.6383 | 102 (median 16) | 24 | 0 |
| B | 0.3490 | 0.2925 | 0.4056 | 0.4044 | 12 | 53.8723 | 75 (median 9) | 14 | 0 |
| C | 0.2915 | 0.2850 | 0.2979 | 0.3422 | 20 | 52.7021 | 150 (median 113) | 47 | 0 |
- B vs A: err +0.8% [-9.1%, +13.9%]; lower on 10, higher on 7 (by > .001); mae +3.7%; recovery +0 -7
- C vs B: err -16.5% [-29.6%, -6.6%]; lower on 9, higher on 3 (by > .001); mae -15.4%; recovery +8 -0
