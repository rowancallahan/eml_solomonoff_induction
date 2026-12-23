# Sparse linear regression with a few mild terms (working notes)
Data: auditor's open family, seeds 810,000-810,099 (audit/family.py). Ours = a331ec8.
- `gap_block.py`, `mild_drive.py`, `mild_shard.sh`: the runs. `loss.py`: truth against our answer. `decide.py`: reported equation, averaged prediction, equation closest to it.
- Old linreg sets, N = 50, one product: 6 real misses, truth 6-14 nats above our answer in all 6: search. The two other counted misses have the true form (factored); corrected by the auditor (grid-audit 0b18cd5): 53 of 60 right on linreg, not 51.
- Family, first 30 sets, the 7 with the largest excess error plus one with nothing detectable: the truth is below our answer in all 8, the detectable terms alone in 7 (level in 1): model, not search.
- Search variants tried: 4 (wide.py: gap / redraws 15 / 3, 40 / 3, 40 / 12, 1000 / 6). Solved 1 of 22 cases on the old misses; restarts agreed on a wrong state. Not adopted.
- Detectable terms against the empty equation, nats: a plain x costs ln p + 2.16 (grammar) + .69 (root count), less ln K! for the set. 810005: fit +67.3, coefficients -18.1, ln p -35.3, count -4.2, order +6.6, grammar -23.2 = -6.9.
- decide.py: the answer changed, not the posterior. Size rule fixed before the 100-set run: smallest projection with |avg - eq|^2 <= .1 V.

## Another answer from the same posterior (100 development sets, 810,000-810,099): no gain overall
Variants of the answer tried: 4 (projection, median probability model, closest scored state, plain average). Prior and search unchanged. Median probability model was defined after the projection's result.
- Projection: error .1726 against .1818 (p .48); right terms 48 against 67, false terms .97 against .21 per set. Better on linear sets (-.021, p .003) and at noise 1.0 (-.058, p .0005); these are 2 of 9 overlapping parts, not corrected for that.
- It takes in roots of improbable states; on 810089 one with a pole just outside the training range (error 1.0 against .12).
- Median probability model: .2008, worse (p .09). Plain average: .1702 (p .42), no equation; error 1 on 810020 (map .0002), where an improbable exp state explodes just outside the training range.
- Correction: the first table counted the average as error 1 on 7 sets because one undefined state of negligible weight made it NaN (.2379 before, .1702 after).
- Search or model: the truth, or its detectable part, scores more than .5 nats above our answer in 2 of 100 sets (810011, 810033), where our error is below .003. In the 15 sets with an excess error over the detectable terms it scores below ours: model.
Full table:
| part | n | answer | squared error | against map, p | better / worse by > .01 | abs error | right terms | right vars | found of detectable | false per set | terms, mean / max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 100 | map | 0.1818 |  |  | 0.2720 | 67 | 78 | 599 of 671 | 0.21 | 6.7 / 35 |
| all | 100 | proj | 0.1726 | -0.0092, 0.48 | 17 / 5 | 0.2685 | 48 | 76 | 592 of 671 | 0.97 | 7.5 / 36 |
| all | 100 | half | 0.2008 | +0.0190, 0.087 | 5 / 12 | 0.2958 | 65 | 75 | 595 of 671 | 0.18 | 6.5 / 35 |
| all | 100 | near | 0.1734 | -0.0085, 0.072 | 7 / 4 | 0.2695 | 38 | 50 | 595 of 671 | 0.68 | 7.1 / 35 |
| all | 100 | avg | 0.1702 | -0.0117, 0.42 | 22 / 3 | | | | | | |
| L | 50 | map | 0.1621 |  |  | 0.2426 | 41 | 41 | 333 of 360 | 0.08 | 7.3 / 32 |
| L | 50 | proj | 0.1407 | -0.0214, 0.0026 | 10 / 1 | 0.2303 | 33 | 40 | 333 of 360 | 0.52 | 8.0 / 32 |
| L | 50 | half | 0.1663 | +0.0042, 0.52 | 2 / 4 | 0.2498 | 40 | 40 | 331 of 360 | 0.08 | 7.2 / 32 |
| L | 50 | near | 0.1514 | -0.0107, 0.11 | 5 / 2 | 0.2389 | 26 | 29 | 332 of 360 | 0.50 | 7.7 / 32 |
| L | 50 | avg | 0.1618 | -0.0003, 1 | 11 / 1 | | | | | | |
| M | 45 | map | 0.2239 |  |  | 0.3317 | 21 | 32 | 257 of 302 | 0.38 | 6.5 / 35 |
| M | 45 | proj | 0.2272 | +0.0033, 0.96 | 7 / 4 | 0.3368 | 10 | 31 | 250 of 302 | 1.58 | 7.7 / 36 |
| M | 45 | half | 0.2614 | +0.0375, 0.13 | 3 / 8 | 0.3759 | 20 | 30 | 255 of 302 | 0.31 | 6.3 / 35 |
| M | 45 | near | 0.2170 | -0.0069, 0.63 | 2 / 2 | 0.3293 | 10 | 19 | 254 of 302 | 0.89 | 7.0 / 35 |
| M | 45 | avg | 0.1983 | -0.0256, 0.0009 | 11 / 2 | | | | | | |
| N | 5 | map | 0.0007 |  |  | 0.0290 | 5 | 5 | 9 of 9 | 0.00 | 1.8 / 3 |
| N | 5 | proj | 0.0009 | +0.0002, 1 | 0 / 0 | 0.0359 | 5 | 5 | 9 of 9 | 0.00 | 1.8 / 3 |
| N | 5 | half | 0.0009 | +0.0002, 1 | 0 / 0 | 0.0359 | 5 | 5 | 9 of 9 | 0.00 | 1.8 / 3 |
| N | 5 | near | 0.0009 | +0.0002, 0.25 | 0 / 0 | 0.0359 | 2 | 2 | 9 of 9 | 0.60 | 2.4 / 4 |
| N | 5 | avg | 0.0009 | +0.0002, 0.25 | 0 / 0 | | | | | | |
| N < p | 42 | map | 0.3042 |  |  | 0.3729 | 29 | 31 | 191 of 239 | 0.19 | 5.1 / 32 |
| N < p | 42 | proj | 0.2723 | -0.0319, 0.0063 | 8 / 2 | 0.3597 | 24 | 29 | 193 of 239 | 0.71 | 5.8 / 32 |
| N < p | 42 | half | 0.3028 | -0.0014, 0.88 | 3 / 2 | 0.3836 | 30 | 32 | 191 of 239 | 0.14 | 5.0 / 32 |
| N < p | 42 | near | 0.2896 | -0.0146, 0.19 | 3 / 1 | 0.3687 | 13 | 17 | 192 of 239 | 0.74 | 5.6 / 32 |
| N < p | 42 | avg | 0.2943 | -0.0099, 0.8 | 11 / 1 | | | | | | |
| > 8 linear | 27 | map | 0.3131 |  |  | 0.4211 | 16 | 17 | 342 of 388 | 0.19 | 13.9 / 35 |
| > 8 linear | 27 | proj | 0.2887 | -0.0244, 0.0092 | 8 / 0 | 0.4065 | 9 | 16 | 342 of 388 | 1.00 | 15.0 / 36 |
| > 8 linear | 27 | half | 0.3263 | +0.0132, 0.069 | 1 / 4 | 0.4315 | 15 | 16 | 340 of 388 | 0.19 | 13.6 / 35 |
| > 8 linear | 27 | near | 0.3070 | -0.0061, 0.32 | 3 / 1 | 0.4180 | 7 | 9 | 341 of 388 | 0.78 | 14.4 / 35 |
| > 8 linear | 27 | avg | 0.2791 | -0.0340, 8e-05 | 11 / 0 | | | | | | |
| noise 0.1 | 26 | map | 0.0370 |  |  | 0.0771 | 20 | 21 | 296 of 335 | 0.15 | 11.6 / 35 |
| noise 0.1 | 26 | proj | 0.0343 | -0.0027, 0.98 | 1 / 0 | 0.0764 | 16 | 20 | 294 of 335 | 0.92 | 12.3 / 36 |
| noise 0.1 | 26 | half | 0.0370 | +0.0000, 0.25 | 0 / 0 | 0.0775 | 20 | 21 | 296 of 335 | 0.15 | 11.6 / 35 |
| noise 0.1 | 26 | near | 0.0370 | -0.0000, 0.97 | 0 / 0 | 0.0774 | 16 | 18 | 296 of 335 | 0.42 | 11.8 / 35 |
| noise 0.1 | 26 | avg | 0.0329 | -0.0041, 0.1 | 2 / 0 | | | | | | |
| noise 0.3 | 44 | map | 0.0583 |  |  | 0.1641 | 24 | 33 | 272 of 300 | 0.32 | 7.2 / 23 |
| noise 0.3 | 44 | proj | 0.0786 | +0.0202, 0.32 | 1 / 2 | 0.1798 | 14 | 31 | 268 of 300 | 1.30 | 8.2 / 28 |
| noise 0.3 | 44 | half | 0.0855 | +0.0272, 0.052 | 1 / 5 | 0.1985 | 22 | 30 | 268 of 300 | 0.27 | 7.0 / 23 |
| noise 0.3 | 44 | near | 0.0585 | +0.0002, 0.86 | 0 / 1 | 0.1658 | 12 | 16 | 270 of 300 | 0.86 | 7.7 / 24 |
| noise 0.3 | 44 | avg | 0.0552 | -0.0031, 5e-05 | 3 / 0 | | | | | | |
| noise 1.0 | 30 | map | 0.4884 |  |  | 0.5992 | 23 | 24 | 31 of 36 | 0.10 | 1.6 / 6 |
| noise 1.0 | 30 | proj | 0.4305 | -0.0579, 0.00054 | 15 / 3 | 0.5650 | 18 | 25 | 30 of 36 | 0.53 | 2.3 / 8 |
| noise 1.0 | 30 | half | 0.5119 | +0.0235, 0.36 | 4 / 7 | 0.6279 | 23 | 24 | 31 of 36 | 0.07 | 1.4 / 5 |
| noise 1.0 | 30 | near | 0.4600 | -0.0284, 0.067 | 7 / 3 | 0.5879 | 10 | 16 | 29 of 36 | 0.63 | 2.1 / 7 |
| noise 1.0 | 30 | avg | 0.4577 | -0.0307, 0.54 | 17 / 3 | | | | | | |

mean error: map 0.1818, detectable terms 0.1979, all true terms 0.0293 | excess over the detectable terms > .01: 15 sets, sum 3.23
truth or its detectable part scores above map by > .5 nats (search):   seed cell   p   N  k  m  noise   map  o_seen  d_true  d_seen
810011    M 113 489 22  3    0.1 0.001   0.000   0.703   0.703
810033    M 227 463 31  2    0.1 0.002   0.001  12.122  12.122 | other noise model, not comparable: []
  seed cell   p   N  k  m  noise   map  proj   avg  o_seen  d_seen  d_true  map_K  proj_K    w0
810043    M  58 258  8  3    0.3 0.014 0.006 0.007   0.004  -0.326  -0.326     10      12 0.360
810035    M  16  89  2  2    0.3 0.029 0.028 0.023   0.009  -3.501  -3.501      4       6 0.229
810085    M  23  78  3  1    0.3 0.053 0.053 0.050   0.036  -5.107  -9.193      2       2 0.856
810009    M   9  87  2  3    0.3 0.065 0.062 0.060   0.027  -6.530  -6.810      2       3 0.438
810089    M  38  57  7  1    0.3 0.122 1.000 0.114   0.062  -2.980 -21.168      4       8 0.718
810025    M 318 189 39  2    0.1 0.125 0.126 0.113   0.021  -6.429 -17.458     17      17 0.373
810054    L 126 148 35  0    0.3 0.203 0.212 0.196   0.183 -13.430 -80.384     15      15 0.288
810028    L 126 148 31  0    0.3 0.223 0.209 0.183   0.155 -14.765 -69.152     15      15 0.286
810014    L  10 116  3  0    1.0 0.258 0.103 0.105   0.146  -1.589  -0.675      1       3 0.348
810095    M 123 131  7  3    1.0 0.747 0.746 0.713   0.528  -5.204 -67.136      1       1 0.861
810076    L 666  83 19  0    0.1 0.790 0.717 0.699   0.012 -14.556 -27.097      1       5 0.659
810023    M 103  84  8  1    1.0 0.890 0.821 0.695   0.714  -5.775 -51.601      2       2 0.410
810029    M 293 105  8  1    1.0 1.000 0.508 0.525   0.662  -0.133 -49.516      0       2 0.326
810005    M 357  63  4  3    0.3 1.000 1.000 0.970   0.071  -6.875  -5.336      0       0 0.882
810051    M 311  97  6  2    1.0 1.000 1.000 0.997   0.662  -6.250 -51.171      0       0 0.778

## Test of one prior on the number of roots (written 23 December, before any run)
- **Prior:** P(K) = 1 / ((K + 1)(K + 2)) for K roots, all roots alike, in place of 2^-(K + 1). It is the geometric prior with its rate integrated out over U(0, 1), and sums to 1. Everything else unchanged. Patch: notes/patches/size_prior.patch (prior: model.py; the same term in the fast scores: infer.py). No constant, one variant, no tuning, saved states not consulted.
- Why not the grammar price (2.16 nats per plain x) as well: cutting it for all roots alike would push the sum above 1, because the reserve it holds is for pointers to earlier subgraphs, which later roots can use.
- **Expectation:** against the empty equation it charges .41 nats MORE for K = 1 or 2, .22 more for 3, .06 less for 4, 5.5 less for 15, 15 less for 32. So it can help with many terms, and cannot repair the near ties with 1-3 terms (810014, 810029) by itself.
- **Marks (coordinator), all must hold; 810,100-810,199, ours only, same host, both arms side by side:** squared error lower with p < .05 (sign flips); right terms not lower; false terms per set at most .30; nearly linear laws no worse.
- "No worse" as in the three-arm test: error in range at most 2% higher, right not down by more than 1; 48 laws with fresh seeds 764,048-764,095.
- If one mark fails: stop, no second discount.
- Run log: at 184 of 296 fits the host killed one fit (810145, new prior) for memory: 4 fits of up to 3.9 GB on 15 GB. Nothing was read. Only the missing fits run on, with 3 processes instead of 4, both arms alike.

## Correction: search misses in the family are 4 of 100, not 2, and one costs a lot (subset_check.py)
The first check compared our answer only with all true terms and with all detectable ones. With the best-scoring subset of the true terms (greedy, a lower bound): above our answer by > .5 nats in 810033 (+12.1), 810005 (+5.5), 810047 (+2.2), 810011 (+.7). On 810005 we return the empty equation (error 1.0); x355 + x224 + x193 + sin(c x224) has .195. The other three cost less than .003 each.
So the earlier "search is not what costs error" holds for 99 of 100 sets, not for 810005. Best subset overall: error .1729 against ours .1818.

## M sets against Operon (21 of 45, provisional): ours .289, Operon .196
Four sets make more than the whole difference: 810051, 810005, 810023, 810075. We return the empty equation in three and one true and one false input in the fourth; Operon returns 3 to 5 terms, mostly true inputs. Except on 810005 its terms score below ours (-4.5 to -14.5 nats, false ones left out): price.

## Which rival rows count (written 23 December, 05:28 UTC, before any file of rest 4 or 5 existed)
Each shard has one host, and only its rows count, even if another host runs the shard too: gap 0, rest 0: noise. gap 1, rest 1: grid-pysr-b. gap 2, rest 2: grid-pysr-a. gap 3, rest 3, rest 5: grid-v2-wide. rest 4, 6, 7: synthesis. gap 4 is contained in rest. A second run is kept and not graded.
- 05:35 UTC: rest 0 drifted twice on noise (+53%, -30%; both runs kept as .drift on branch noise, 8a8f826, not graded) and moves to grid-pysr-b, whose rows count.
- 05:36 UTC: swap before either file exists: rest 4 counts from grid-pysr-b, rest 0 from synthesis. All others as above.
- 05:43 UTC, FINAL: the swap is withdrawn, neither file exists yet. rest 0 counts from grid-pysr-b (running there), rest 4 from synthesis.
- 06:47 UTC: rest 2 drifted twice on grid-pysr-a (+20.1%, +20.2%; both kept as .drift, 8f681ca, not graded, not opened by me) and moves to the srbench session; its rows count.
- 07:02 UTC: rest 4 of 8 drifted twice on synthesis (+53%, -28%; .drift files not graded, not opened by me). It moves as two halves, the same 9 sets: 4 of 16 to grid-pysr-b (mild_rest_4.jsonl), 12 of 16 to grid-pysr-a (mild_rest_12.jsonl).

### Result (23 December, 05:52 UTC): FAILED on the error mark, not adopted, no second discount
| mark | a331ec8 | new prior | |
|---|---|---|---|
| squared error, 810,100-810,199 | .1727 | .1708 | p .063: FAIL (needed < .05) |
| right terms | 67 | 70 | pass |
| false terms per set | .13 | .12 | pass |
| nearly linear laws, 48 | .01009, 31 right | .01009, 31 right | pass; the same equation in all 48 |
The error changes by more than .01 in 3 sets of 100, each time for the better (810127, 810167, 810170); right terms 3 gained, 0 lost. The direction is the expected one, the effect is small. 1 variant tried.
Full output:
family all        n 100 | mse 0.1727 -> 0.1708, p 0.0632, better/worse by .01 3/0 | right 67 -> 70 | found 493.0 -> 499.0 of 564.0 | false per set 0.13 -> 0.12 | median s 13.0 -> 13.5
family L          n  50 | mse 0.1786 -> 0.1765, p 0.501, better/worse by .01 1/0 | right 38 -> 40 | found 253.0 -> 254.0 of 278.0 | false per set 0.06 -> 0.04 | median s 10.2 -> 9.6
family M          n  45 | mse 0.1773 -> 0.1754, p 0.252, better/worse by .01 2/0 | right 24 -> 25 | found 233.0 -> 238.0 of 279.0 | false per set 0.22 -> 0.22 | median s 33.7 -> 35.9
family N          n   5 | mse 0.0723 -> 0.0723, p 1, better/worse by .01 0/0 | right 5 -> 5 | found 7.0 -> 7.0 of 7.0 | false per set 0.00 -> 0.00 | median s 74.4 -> 67.9
family > 8 linear n  22 | mse 0.2230 -> 0.2205, p 0.501, better/worse by .01 1/0 | right 13 -> 14 | found 247.0 -> 252.0 of 277.0 | false per set 0.18 -> 0.18 | median s 15.1 -> 15.4
family noise 1    n  35 | mse 0.4211 -> 0.4182, p 1, better/worse by .01 1/0 | right 26 -> 27 | found 50.0 -> 51.0 of 59.0 | false per set 0.09 -> 0.09 | median s 8.2 -> 7.4
near n 48 | mse 0.01009 -> 0.01009 (+0.0%) | mse_ex 0.0644 -> 0.0644 | right 31 -> 31
marks: {'error': 'FAIL', 'right': 'pass', 'false': 'pass', 'near': 'pass'} -> FAIL: stop

[exited with code 0]

## Noise 1.0, 21 sets with rival rows (noise1.py): ours .493, Operon .357
- The detectable terms with their true coefficients leave .504, least squares on them .514, on all true terms .078: our error is the terms the grade calls undetectable.
- Our best / second / third state: .492 / .443 / .425 (not tested; sets where we are behind). Best of the three chosen with the truth: .379.

## Linear packages, 100 development sets (results/mild_table_linear.txt)
Pure linear sets: BEHIND in squared error against spike-and-slab on x (.131 v .162, p .013; own fit .112, p .0003) and lasso on x (one-SE .113, p .003; own fit .101, p .007); level in right terms (41 v 42 of 50). All sets: ahead of every arm in right terms; in error no arm is significantly ahead, and ten are not separable from us (eight own fits, both one-SE lassos). The message to the coordinator said seven own fits; susie50_lib_own (p .078) was left out.

## linear_only on the 50 linear sets (linear_arm.py, linear_report.py, results/mild_linear_only.txt); one variant, a331ec8 as it is
Error .105 against .162 for the default (p 7e-5), .131 spike-and-slab on x (p .006), .113 / .101 lasso on x (level); right 40, default 41, spike-and-slab 42. In 2 sets it keeps every input (252 and 83 false terms); .21 false terms per set in the others.
The default's deficit is the price per term (ln p + 2.9 against about ln(p / 5)): three sets carry 1.18 of 1.57, and spike-and-slab's equation is .07 to 1.45 nats below ours in all 8 sets where it wins by more than .02. An option for users who know the problem is linear; no gain of the default method.

## Confirmation of linear_only on the 50 linear sets of 810,100-810,199 (written before the run; linear_only and the linear packages have not seen them, our default has)
Same code, no change. Main comparison: squared error of linear_only's equation against spike-and-slab's equation (x, size 5), sign flips, p < .05 confirms. Beside it: against its own fit, lasso (one-SE, own fit), our default; right terms; number and size of 'keep every input' answers. Reported whatever comes out.
- Against our default (rows of the prior test): .139 v .179 (p 1e-5), right 43 v 38 of 50, false terms .14 v .06 per set, no 'keep every input' answer. The main comparison, against spike-and-slab, waits for grid-linear's rows.
- Printer (found by the synthesis session): decide.text declared all inputs positive, so sympy could turn sqrt(x**2) into x on normal inputs. Now real=True, and eq() stops if the printed equation is not the model's on the training inputs. No reported equation affected: prior test 0 of 200; decide.py's median model reprinted, no value changes; 1 of 3,000 unreported states differs (810093, 30th best).

## Hidden mild terms: found, false, missed (810,000-810,099, development)

Counts are the auditor's (grid-audit fdc69c3). `small_terms.py` adds PySR and Operon and the split by size and kind on the 71 sets every arm has; these hold all 25 sets of (a), so all 41 detectable terms (`results/mild_small_terms_71.txt`). A further 43 mild terms on M sets with k >= 2 are below the detection line.

`misses.py` compares, for each missed term, the best state that holds it with the best state that does not, over our roots and the true terms (`results/mild_misses_100.txt`). Of the 15 misses of the graded run: 3 by search (810005 sin +5.5 nats, 810033 x55 x142 +15.5, 810011 x34 x78 +.7), 12 by price (-1.3 to -8 nats). A 16th, 810043 sin(x4) (+1.0), was found in the graded run and missed in the rerun with a time budget.
Limits: the pool uses the truth, so err_best is not reachable evidence; it holds only our roots and the true terms, so "price" means that no state in that pool pays, not a proof. My first version labelled x157 x190 (810033) as search; it had no comparison without the term, and is price.
In 6 of the 12 price misses the input does carry a symbolic term, of another form (e.g. sqrt(exp(x79)) for x79^2, sin(x39) for sin(c x39)).
At 810033 the product alone costs 14.5 nats and pays only together with x142: a one-root-at-a-time move cannot reach it.

Right input flagged as non-linear, wrong form (new columns in `results/mild_small_terms_71.txt`): of our 15 misses, 5 are flagged, 1 product has one of its two inputs flagged, 9 are not flagged. Found or flagged, of 41: ours 31, spike-slab library 33, susieR library 30, lasso library 36, Operon 28, PySR 26. Inputs wrongly flagged per set: ours 0, spike-slab 3.0, susieR 2.3, lasso 17.7, Operon .44, PySR 1.8-2.0. So we are not ahead in telling which inputs are non-linear; we are ahead in not flagging wrong ones.

### Result of the linear_only confirmation (grid-linear fee60da; results/mild_linear_only_2.txt)
NOT confirmed: linear_only .1389 against .1478 for spike-and-slab's equation, difference -.0089, p .051; the mark was p < .05. Same direction as on the first 50 sets (.105 v .131, p .006), a third of the size. Right 43 v 44. Level with lasso one-SE in error (.137, p .87), far more right equations (43 v 15). Own fit (.126) ahead of spike-and-slab's own (.140), p .03, uncorrected and not the main comparison.
Our default is behind spike-and-slab's equation again: .179 v .148, p .006 (first 50 sets: .162 v .131, p .013); 88% of the summed deficit is at noise 1.0. Right 38 v 44.

### Second hundred (810,100-810,199, now open development too; results/mild_small_terms_second.txt, mild_misses_200.txt, mild_paths.txt)
Ours: 29 of 45 detectable mild terms found (first hundred 26 of 41); false symbolic terms .17 per M set, .06 per linear set (3 of 50; first hundred 0 of 50). 16 misses: 13 price, 3 search; 5 of the 16 flag the right input as non-linear.
The 3 search misses are one set, 810111 (p 97, N 97): sin(2.54 x20), x72^2, sin(2.43 x79); together +8.1 nats, no single one more than +.6, best pair +1.8.
Cause visible in the code, not tested: for p > 12 `pick` chooses inputs from {x, u(x)}, sin and cos at frequency 1 only (`simple(single=True)`); the frequency grid is used for p <= 12. 810005 (sin(2.67 x224)) has the same pattern. A joint move of a product with its input, or x with a curve in x, does not reach 810111: these inputs have no linear term.
The first table I made here counted 11 of 45: raw seconds on a busy host without a host factor were read as failures by the grader's time limit. Counts above are without the time rule; 10 of the 100 runs took over 120 raw seconds.

## Frequency grid when picking inputs for p > 12 (written before the runs; variant 1 of 1)
Change: `simple` gives the grid sin / cos(c x), exp(c x) also to `pick` (notes/patches/pick_grid.patch). For p <= 12 list and order unchanged. No prior change. It replaces the joint move, which could not reach 810111.
Before any fit: a331ec8's `pick`, from the reported state, drops x224 at 810005 and x20, x79 at 810111; with the grid it keeps them.
Runs: tune = 810,000-810,199 with p > 12, grid only against the stored rows, a check of harm; fresh = 810,200-810,299, paired; waves = the sets of 810,700-810,999 with p > 12 and a detectable sin / cos, paired. waves is my addition: the known cases are 2 in 200 sets, so 100 sets alone would hold about one.
The minimum amount for error was redefined by the owner as max(.01, 10% of the gap to the leader) after the runs had started and before any row was read; this mark limits HARM (lower end of the improvement > -amount), so a larger amount would loosen it: it stays at .01, the smallest value the rule allows. No rival rows exist on fresh or waves; on 810,000-810,099 the rule gives .01 as well.
Marks, all needed (posterior.py, 80% intervals, its sceptical prior for own variants): on fresh, lower end of the error improvement > -.01, of right answers > -3 points; false symbolic terms per L set <= .05 (mean); median time at most +20%. On fresh + waves, sets with a detectable mild term: share of sets with more terms found minus share with fewer, lower end > 0 (flat prior). waves is enriched, so that share is no rate for the family.
810,300-810,399 and 810,400-810,699 stay untouched for the optimization of the prior.

### Harm check on 810,000-810,199, p > 12 (grid_harm.py, rows from grid-v2-wide 6d1fdd8; not a claim, two of the sets motivated the change)
Same answer in 185 of 189 sets, all 92 L sets among them. Of the 4 that change, 810005, 810111 (the two it was made for) and 810107 score higher; 810045 scores 1.8 nats LOWER, though its equation is now right: there the search lost a better-scoring state. Error .1825 -> .1773, right 126 -> 128, mild terms found 75 -> 80 of 106, false symbolic terms 16 -> 15. No times: the stored base ran on another host.

### Result of the frequency-grid test: NOT passed (results/grid_report.txt; fresh from noise 0c449b2, waves from here; one variant)
Marks: error pass, right answers pass, false symbolic terms on L pass (0 per set), median time pass (+8%); MORE HIDDEN TERMS: FAIL. Of 67 sets with a detectable mild term, more were found in 3 and fewer in 1: +2.7 points, 80% interval -.8 to +7.0, "open".
Fresh, 100 sets: error .1729 -> .1654 (improvement +.006, 80% +.002 to +.013: ahead, amount open), right 69 -> 69, mild terms found 40 -> 42 of 65, false symbolic terms on M and N .26 -> .32 per set. Waves, 28 sets: error .1497 -> .1390 (open), right 11 -> 11, found 33 -> 35 of 53.
Five sets change by more than .01 in error or in terms found: the score of our answer rises in four (+148, +91, +14, +2 nats) and falls in one (810727, -1.4; error .161 -> .241).
Not adopted, by the rule written before the run. It is a small effect that this test was too small to settle, not a finding that the change does nothing.

## DRAFT marks for the combined search candidate (2afce91 + pick_grid.patch) against a331ec8 (written before the verdict on 2afce91 and before any run of the combination)
Data: 500 new family sets, drawn as they come (no selection), seeds from the auditor. A change seen in 2-4% of the sets gives 10-20 changed sets.
Claim, both needed, 80% intervals of posterior.py with its prior for own variants: improvement in error, lower end > 0; improvement in right answers, lower end > 0. At least 8 sets must differ by more than .01 in error or in right / not right: the bootstrap interval lies above 0 as soon as one set is better and none is worse, so few changes prove nothing.
No harm: false symbolic terms per L set <= .05 and no more than +.02 against a331ec8; on M and N not more than +.10 per set; median time <= +20%.
Size of the effect: the frequency grid alone gained .0026 in error and .35 points in right answers per set on 287 sets (100 fresh, 187 earlier ones without the two that motivated it). If the combination does no better, 500 sets pass the right-answer mark in about half of the cases, 1,000 in 86%.
CONFLICT with the owner's rule: a mean gain of .003 to .0075 can never clear the minimum amount of .01, with any number of sets. Passing these marks therefore means "small gain, no harm", and the owner would have to accept that for a change that removes a special case; otherwise the combination cannot be adopted on family sets.

## FINAL rival table, 810,000-810,099 (development; results/mild_table_final.txt, mild_small_terms_final.txt; rows: results/mild_arms_final.jsonl.gz)
Ours = a331ec8. Rivals' rows: one host per shard (fetch_rows.sh), picks by mild_arms.py (the auditor's pysr_pick.py, operon_pick.py), size limit 30, `_big` 120. Linear packages: grid-linear cdff84e; `_x` inputs only, `_lib` with a library of curves and products; `_own` = the package's own shrunken or averaged fit, no equation, graded on error only. 95% intervals of posterior.py, flat prior, not corrected for 32 comparisons. Improvement = median of the posterior, so it can differ a little from the difference of the means.
- Right equations: ours 68 of 100; next spike-and-slab x 53, susieR x 48. Ahead by the amount of every arm.
- Error, all: ours .182. Level ("open") with Operon's declared pick .187, lasso one-SE x .204 and the own fits, among them the spike-and-slab library's .171, the lowest mean of all. Ahead of the other arms.
- Purely linear sets: BEHIND spike-and-slab x (.131 against .162; own fit .112) and lasso x (one-SE .113, own .101) in error; right equations 41 v 42 for spike-and-slab.
- Mostly linear with mild terms: BEHIND the spike-and-slab library's own fit (.178 v .224); Operon's declared pick (.182) open.
- Notes: linear_only, our option, is not in the table; it kept every input in 2 of the 50 L sets (252 and 83 false terms).
- Confirmed by the auditor (08:17 UTC): same grades in all 33 arms, all 800 rival picks identical when made again, no drifted row counted. Footnote: our run on 810043 exists twice with different equations, both cut by the clock at about 111 s; the table uses our one complete run for all sets (right there). With the other run it is 67 right instead of 68, the same error.
