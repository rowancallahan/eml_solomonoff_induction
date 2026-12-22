# Whole-product EML-node prices (branch prior-mix): scores only

**Verdict: worse than today's prices on both sets of stored scores, so no fits were run. Seeds 4,200-4,319 are untouched.** The differences are small (1 to 3 draws). By the rule set beforehand (fits only if it is not worse here) the idea is closed, and the present op prices stay. They are chosen by hand.

## The rule
An equation costs 1 bit per EML node of its circuit. A product of powers is one symbol, exp(u + sum r_i ln g_i): K + 1 nodes for K factors. An exponential factor exp(u) needs no node of its own. Code: `prod_price.py` (the search is not changed).

**Kraft.** Every graph is first brought to a normal form (products flattened, equal factors merged, exp of logs and ln of products resolved, constants pulled out). The code is over normal forms:
1. Next symbol: weights 1 (no node) or 1/2 (one node), sum 12, so LZ = log2 12 = 3.58 bits.
2. Number of factors: Geometric(1/2) = K + 1 bits, which is exactly the node count. The factors are a set, so log2 K! comes back, as for the roots.
3. Exponents: the model's own rational code, sum over r != 0 at most 1.
4. Names, free constants, pointers and roots as today.

Each step sums to at most 1, so the whole does. In the search, trees with one normal form would have to count as one state; that part was not built.

**Checks** (`check 6`): 63,576 constant-free trees of up to 6 symbols built from products, powers, exp, ln and neg over two inputs. The normal form keeps the values of every tree tested. Of 8,480 functions, 84 still have more than one price. All those printed involve |x| next to a factor that already forces x >= 0; up to 5 symbols it is 2 of 1,721. Mass of all distinct trees of up to 4 symbols: 0.27; of all graphs with up to 2 roots of up to 3 symbols: 0.57; exponents 0.88.

## Block 1 (seeds 3,000-3,119)
Truth against the best stored wrong answer of the two arms, same evidence, three price lists:

| draws | n | today | per-op | whole product |
|---|---|---|---|---|
| all | 72 | 7 | 2 | 4 |
| without negative binomial | 43 | 6 | 1 | 3 |
| negative binomial | 29 | 1 | 1 | 1 |

n = draws with a stored wrong answer; entries = truth ahead. In the other 48 there is nothing to compare. The five draws that change (truth ahead by, nats):

| seed | truth | today | per-op | whole product |
|---|---|---|---|---|
| 3021 | x9^2 / (x1 sqrt(x5)) | 1.2 | -0.4 | 2.6 |
| 3062 | x1 x2^2 | 2.1 | -0.7 | -0.4 |
| 3074 | x1 x2^2 / x3 | 3.6 | -0.2 | 2.8 |
| 3085 | x21 + x9 + x36 x38 | 0.0 | -0.2 | -0.3 |
| 3106 | x2^3 / (c + x2^3) + x3 + x1 | 0.7 | -1.1 | -5.3 |

So the repair works for two of the four lost draws, those with three factors, and not for the two with two factors.

Limits: the wrong answers were found by searches under today's and per-op prices, so answers the new prices would prefer are missing (this favours the new prices). 15 stored answers were cut at 300 characters and are left out. On 4 negative binomial draws the stored evidence of an answer could not be reproduced; everywhere else it agrees to 0.05.

## The 120 older DEV runs (seeds 2,000-2,999)

| states | prices | recovered | gained | lost |
|---|---|---|---|---|
| stored | today | 53 | | |
| stored | per-op | 53 | 0 | 0 |
| stored | whole product | 52 | 0 | 1 |
| + truth added | today | 66 | | |
| + truth added | per-op | 67 | 2 | 1 |
| + truth added | whole product | 65 | 2 | 3 |

Lost with the truth added: 2024 (T ln(x/y)), 2085 (x2^2 x4 / x8), 2126 (sqrt(x^2 + y^2)). Gained: 2015, 2171 (both one sine and linear terms).

## Why
Bits for one input name-free (p = 1):

| | today | per-op | whole product |
|---|---|---|---|
| x1^2 | 7.7 | 10.2 | 13.4 |
| x1 x2 | 10.3 | 13.5 | 18.9 |
| x1 x2^2 | 15.0 | 20.1 | 20.1 |
| x1 x2^2 / x3 | 22.7 | 30.1 | 26.2 |
| x9^2 / (x1 sqrt(x5)) | 28.3 | 37.6 | 28.2 |
| sqrt(x1^2 + x2^2) | 24.7 | 31.3 | 41.1 |

The nodes do get cheaper, but each factor must now state its exponent, and in a complete code even the exponent 1 costs about 3 bits. That pays off only from three factors on. Short products and single squares, the common case, get dearer. Making the exponent 1 cheaper would be a number chosen by hand again.

The exponent code wastes some mass (0.88 used). With a tight one (a check, not a second attempt) no block 1 draw changes sides; on the DEV runs the totals are 52 and 66 instead of 52 and 65.
