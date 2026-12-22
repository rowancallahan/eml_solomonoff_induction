# Op prices from one rule: counting EML nodes (branch prior-mix)

**Verdict: as written, the rule does not pass. Recovery 46 -> 42 of 120 (the mark was at most 2 down); squared error -0.1% [-7.9%, +8.2%] (the mark was at most +3%). Block 2 (seeds 3,200-3,319) was not run.** Nothing is merged.

## The rule
1. Every op is an EML circuit. Weight = 1 bit per EML node + the cost of its fixed constants.
2. Nodes: add, sub, neg, weight c *, shift c +, input, 1, pointer 0; exp, ln, sin, cos, eml 1; sq, cube, inv, sqrt 2; mul, div 3.
3. Fixed constants cost their rational code relative to 1: +-1 and +-i 0, 2: 1.17, 3: 2, 1/2: 2 bits. Free constants, names of inputs and pointer targets are paid as today.
4. All weights are normalised by one number, LZ = log2(sum of 2^-weight) = 3.49 bits per symbol, so the Kraft sum is exactly 1.
5. 1 bit per node is a principle, not a tuned value: the number of nodes is geometric with rate 1/2, the same rule as for the number of roots.

It replaces 16 hand-chosen op prices and 3 leaf prices. The node counts are the ones given in the request; I did not derive them again. Code: `notes/patches/node_prices.patch` on f258d6a, arms by `node_price_arms.sh`. Checks: node sum 1; log priors equal the formula to 1e-12 on 220 graphs.

**Before any new run**, rescoring the 120 older saved DEV runs (`prior_mix.py nodeprice`): 53 recovered with both price lists; 52-54 for 0 to 3 bits per node, so the size of the step hardly mattered there.

## The test
f258d6a (branch synthesis) with today's prices against the same code with the rule. sim_rand seeds 3,000-3,119, family = seed mod 6, 300 s x host factor per draw, 8 GB, both arms of a draw back to back on one host. Marks fixed before any result; if block 1 failed, stop.
90 draws ran here (host factor 1.33 and 1.15, reruns 1.16), 30 on a second host (1.56, reruns 1.4), returned unread. A deadline bug in the base code (a state adopted after the deadline lost its prior) was found during the run: fixed in both arms by the one line of 1f2ca96, and the 14 draws that could have been touched were rerun in both arms (`node_price_redo.py`). Rows: `results/node_prices_block1.jsonl`.

## Why recovery falls
No draw is gained, four are lost. In all four the truth holds a product or ratio (in 3085 the rule tips a near tie by 0.4 bits), and the new answer really has the higher posterior under the new prices, so this is the price and not the search.

| seed | truth | extra bits of the truth over the new answer: today | with the rule | new answer |
|---|---|---|---|---|
| 3021 | x9^2 / (x1 sqrt(x5)) | 9.3 | 16.7 | exp(ln x1 + ln x9 + x5) |
| 3062 | x1 x2^2 | 2.6 | 6.7 | exp(ln x2 + x1) |
| 3074 | x1 x2^2 / x3 | 3.7 | 9.2 | exp(ln x1 + ln x2 + x3) |
| 3085 | x21 + x9 + x36 x38 | 8.2 | 8.6 | the same without x9 |

- mul and div become the dearest ops (3 nodes, 6.5 bits with LZ against 4.3 today), while exp and ln stay about where they were (4.5 against 4.3) and sin and cos get cheaper (4.5 against 5.8). Three of the four are products of powers.
- mult_log shows it in the error too: +16.7% [+4.6%, +35.0%]. law +12.2%, lin_odd -23.0%, both with intervals that include 0.
- **Squared error hardly tests the prices here.** 35 of the 120 draws are negative binomial with errors near 0.76 in both arms, and they make up most of the mean. On the other 85 draws (a split I made after seeing the data) the rule is worse: +2.0% [+0.3%, +5.3%].
- MAE +4.3%. Equations a little shorter (21.9 against 23.0 symbols). 90% intervals cover 85.6% against 87.8% of the constants of recovered runs. Time the same. One run with the rule gave no answer (3059, negative binomial, neither arm recovers it; scored as error 1).

## A possible repair (not tested)
The rule prices each op alone, so it counts too many nodes for products of powers. x1 x2^2 is exp(ln x1 + 2 ln x2): 3 nodes, but the rule charges 5 (mul 3 + sq 2). For 3021 it charges 10 nodes where 4 are enough (three ln, one exp). Counting the nodes of the circuit for the WHOLE product would be closer to the idea, and would lower the price of exactly the truths lost here. It needs a new check of the Kraft sum, and a test on draws not used here: this block showed the problem, so it cannot also confirm the repair.

## All numbers

**all** (n = 120)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| today | 0.2850 | 0.2730 | 0.2969 | 0.3302 | 46 | 23.0000 | 78 (median 24) | 58 | 0 |
| nodes | 0.2847 | 0.2675 | 0.3019 | 0.3444 | 42 | 21.9076 | 80 (median 23) | 53 | 1 |
- nodes vs today: err -0.1% [-7.9%, +8.2%]; lower on 12, higher on 20 (by > .001); mae +4.3%; recovery +0 -4

90% intervals, today: 0.878 of 156 constants covered (recovered runs)

90% intervals, nodes: 0.856 of 146 constants covered (recovered runs)

**law** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| today | 0.3245 | 0.2673 | 0.3818 | 0.3657 | 7 | 18.7500 | 96 (median 31) | 13 | 0 |
| nodes | 0.3641 | 0.3522 | 0.3759 | 0.4167 | 5 | 18.7000 | 94 (median 44) | 10 | 0 |
- nodes vs today: err +12.2% [-6.1%, +34.7%]; lower on 2, higher on 6 (by > .001); mae +14.0%; recovery +0 -2

**lin_odd** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| today | 0.2920 | 0.2736 | 0.3104 | 0.3258 | 6 | 28.8000 | 70 (median 31) | 9 | 0 |
| nodes | 0.2249 | 0.2298 | 0.2200 | 0.2962 | 5 | 22.0000 | 55 (median 25) | 9 | 0 |
- nodes vs today: err -23.0% [-50.8%, +1.0%]; lower on 2, higher on 2 (by > .001); mae -9.1%; recovery +0 -1

**mult_log** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| today | 0.2950 | 0.3063 | 0.2837 | 0.3707 | 8 | 14.9000 | 81 (median 30) | 11 | 0 |
| nodes | 0.3442 | 0.3386 | 0.3497 | 0.4121 | 7 | 20.3000 | 96 (median 51) | 12 | 0 |
- nodes vs today: err +16.7% [+4.6%, +35.0%]; lower on 1, higher on 7 (by > .001); mae +11.2%; recovery +0 -1

**periodic** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| today | 0.2238 | 0.1553 | 0.2924 | 0.2426 | 11 | 19.5000 | 85 (median 41) | 16 | 0 |
| nodes | 0.2254 | 0.1649 | 0.2860 | 0.2590 | 11 | 16.8421 | 108 (median 45) | 15 | 1 |
- nodes vs today: err +0.7% [-3.0%, +4.2%]; lower on 2, higher on 2 (by > .001); mae +6.8%; recovery +0 -0

**rational** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| today | 0.3925 | 0.4147 | 0.3702 | 0.4582 | 1 | 35.5500 | 94 (median 17) | 7 | 0 |
| nodes | 0.3667 | 0.3391 | 0.3944 | 0.4494 | 1 | 30.2500 | 93 (median 15) | 6 | 0 |
- nodes vs today: err -6.6% [-18.8%, +11.3%]; lower on 4, higher on 2 (by > .001); mae -1.9%; recovery +0 -0

**sparse_lin** (n = 20)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| today | 0.1821 | 0.2210 | 0.1432 | 0.2180 | 13 | 20.5000 | 39 (median 8) | 2 | 0 |
| nodes | 0.1828 | 0.1804 | 0.1852 | 0.2329 | 13 | 23.1000 | 31 (median 8) | 1 | 0 |
- nodes vs today: err +0.4% [-25.0%, +35.5%]; lower on 1, higher on 1 (by > .001); mae +6.8%; recovery +0 -0

**random, p <= 13** (n = 73)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| today | 0.2952 | 0.2598 | 0.3305 | 0.3436 | 24 | 18.3699 | 66 (median 21) | 35 | 0 |
| nodes | 0.2989 | 0.2772 | 0.3206 | 0.3652 | 21 | 17.6667 | 73 (median 21) | 32 | 1 |
- nodes vs today: err +1.3% [-6.7%, +10.1%]; lower on 6, higher on 12 (by > .001); mae +6.3%; recovery +0 -3

**random, p >= 50** (n = 47)

| arm | err | err_in | err_ex | mae | recovered | length | secs | full_run | no_answer |
|---|---|---|---|---|---|---|---|---|---|
| today | 0.2691 | 0.2935 | 0.2447 | 0.3093 | 22 | 30.1915 | 96 (median 45) | 23 | 0 |
| nodes | 0.2625 | 0.2524 | 0.2727 | 0.3121 | 21 | 28.4043 | 90 (median 28) | 21 | 0 |
- nodes vs today: err -2.4% [-17.8%, +16.1%]; lower on 6, higher on 8 (by > .001); mae +0.9%; recovery +0 -1
