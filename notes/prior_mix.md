# One prior for linear and nonlinear truths? (branch prior-mix)

**Verdict: no. None of the candidates (mixture, learned op prices, integrated price) beats v2. Keep the v2 prior.** `graph_eml.py` is unchanged from 7f6ec0d.
On 120 fresh draws v2 recovers 53; the candidates recover 52 to 54, each gaining 0-2 and losing 0-1. Even with the truth added to the scored states, they reach 64 to 67 against v2's 66.
There was no finalist, so **the common comparison draws (sim_rand 1,000-1,109, rand_classic 61,000-61,049) and the regression suites were not run**; those draws are still unused. No candidate had its own search run either: everything below rescored states that v2's search had scored.

Code: `prior_mix.py` (usage in its docstring). Rows: `results/prior_mix_dev.jsonl`.

## 1. What the prior misses lose by (`split`, results/rand_diag.jsonl)
"need" = bits the truth is still short after its evidence gain. Price columns = truth minus v2's answer, in bits, mean.

| family | class | n | lev gain (nats, median) | need (bits, median) | LZ | op | leaf | const | ptr | roots (mean) |
|---|---|---|---|---|---|---|---|---|---|---|
| lin_odd | prior | 8 | 2.1 | 7.8 | 4.0 | 2.7 | 4.0 | 0.1 | 0.0 | -0.5 |
| rational | prior | 7 | 3.5 | 5.8 | 4.5 | 5.9 | 1.8 | 1.0 | 0.0 | -0.2 |
| law | prior | 23 | 1.3 | 5.2 | 4.9 | 4.1 | 2.0 | 0.8 | -0.0 | -0.9 |
| all | prior | 45 | 1.7 | 5.2 | 4.2 | 3.9 | 2.1 | 0.6 | -0.0 | -0.7 |
| lin_odd | likelihood | 4 | -1.8 | 19.7 | 8.5 | 6.2 | 7.6 | 0.2 | 0.0 | -1.5 |
| rational | likelihood | 18 | -1.7 | 11.7 | 4.0 | 4.4 | 1.3 | 0.3 | 0.0 | -0.4 |
| law | likelihood | 18 | -1.6 | 10.3 | 3.4 | 3.1 | 0.7 | 0.3 | 0.0 | -0.5 |
| all | likelihood | 47 | -1.9 | 11.1 | 3.3 | 3.1 | 1.3 | 0.2 | 0.0 | -0.4 |

- The symbol price LZ (4.2 bits) and the op prices (3.9) carry it about equally. Naming the inputs adds 2.1. The root count is not to blame (-0.7).
- lin_odd is short by a median of 7.8 bits, rational 5.8, law 5.2. Of the 45 prior misses, 5 are within 1 bit, 10 within 2, 14 within 3.
- Scaling prices, ignoring that most of these are no longer valid codes: LZ x 0.5 flips 4 of 45, op prices x 0.5 flips 5, both x 0.5 flips 12, all bits x 0.5 flips 13.

## 2. Candidates
All prices are renormalised, so every candidate is a proper prior. "leafy" = leaves 4 times as likely as in v2.

- **A, mixtures** (equal weights). A1: P_linear (every root an input; only names and the root count are paid) + v2. A2: P_linear + leafy. A3: v2 + leafy. A5: all three. A4: the choice is made per root, a leaf with probability 1/2.
- **B, learned prices.** Frequencies of all 19 symbols (ops, input, 1, pointer) ~ Dirichlet(A x v2's probabilities), integrated out over the graph.
- **C, integrated price.** All symbol prices x t, then renormalised, averaged over a grid of t. LZ cannot be lowered on its own: v2's code is already full (Kraft sum 1), so a lower LZ is not a distribution.
- **D, not in the brief.** One changed number: the leaf weight (v2: 0.5).

**Kraft check** (`kraft`, passes): for the fixed codes and the Dirichlet, the next symbol's probabilities sum to 1 from any counts; for every candidate, the total over all 81,510 graphs with at most 2 roots of at most 3 symbols is 0.57-0.75, below 1. Mixtures of proper priors are proper.

## 3. The 45 known prior misses (`pairs`)
Truth against v2's old answer only: necessary, not sufficient, and losses are not counted. Last column: median change in the truth's extra bits (negative helps).

| prior | flipped of 45 | sparse_lin | lin_odd | law | mult_log | rational | periodic | bits |
|---|---|---|---|---|---|---|---|---|
| v2 | 0 | 0/1 | 0/8 | 0/23 | 0/3 | 0/7 | 0/3 | +0.0 |
| A1 lin + v2 | 1 | 1/1 | 0/8 | 0/23 | 0/3 | 0/7 | 0/3 | +0.0 |
| A2 lin + leafy | 1 | 1/1 | 0/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.4 |
| A3 v2 + leafy | 0 | 0/1 | 0/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.4 |
| A4 root: leaf 1/2 | 4 | 0/1 | 1/8 | 3/23 | 0/3 | 0/7 | 0/3 | -0.8 |
| A5 lin + leafy + v2 | 1 | 1/1 | 0/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.4 |
| B Dirichlet 2 | 4 | 0/1 | 1/8 | 2/23 | 1/3 | 0/7 | 0/3 | -0.5 |
| B Dirichlet 5 | 3 | 0/1 | 1/8 | 2/23 | 0/3 | 0/7 | 0/3 | +0.0 |
| B Dirichlet 10 | 3 | 0/1 | 1/8 | 2/23 | 0/3 | 0/7 | 0/3 | +0.1 |
| B Dirichlet 20 | 1 | 0/1 | 0/8 | 1/23 | 0/3 | 0/7 | 0/3 | +0.2 |
| B Dirichlet 50 | 1 | 0/1 | 0/8 | 1/23 | 0/3 | 0/7 | 0/3 | +0.1 |
| D leafy x=2 | 0 | 0/1 | 0/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.4 |
| D leafy x=1 | 0 | 0/1 | 0/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.2 |
| D leafy x=4 | 1 | 0/1 | 1/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.9 |
| C one price t=0.5 | 3 | 0/1 | 0/8 | 2/23 | 0/3 | 0/7 | 1/3 | +0.2 |
| C one price t=1.5 | 0 | 0/1 | 0/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.4 |
| C one price t=2 | 1 | 0/1 | 1/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.8 |
| C one price t=3 | 1 | 0/1 | 1/8 | 0/23 | 0/3 | 0/7 | 0/3 | -1.9 |
| C t in .5,1,2 | 0 | 0/1 | 0/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.3 |
| C t in 1,2,3 | 1 | 0/1 | 1/8 | 0/23 | 0/3 | 0/7 | 0/3 | -0.8 |

Free choice of all 19 prices, tuned on these very misses, losses ignored:
- any prices within 1 bits of v2's: at most [10, 10, 9] of 45 flipped (3 climbs)
- any prices within 2 bits of v2's: at most [14, 15, 15] of 45 flipped (3 climbs)
- any prices within 4 bits of v2's: at most [18, 18, 19] of 45 flipped (3 climbs)

## 4. Fresh DEV draws (`dump`, `rescore`)
Seeds 2,000-2,191, family = seed mod 6. Of 192: 53 negative binomial, left out by design (v2 runs over budget on most); 19 over budget (400 s for the run plus scoring the truth, 4.5 GB); 120 scored. The 19 are missing for every prior alike.
"cache" = the states v2 scored. "+ truth" = the truth's own states added, i.e. what a perfect search could see. Family columns are for "+ truth".

n = 120: sparse_lin 20, lin_odd 17, law 25, mult_log 18, rational 19, periodic 21
| prior | cache | gained | lost | + truth | gained | lost | sparse_lin | lin_odd | law | mult_log | rational | periodic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 53 | 0 | 0 | 66 | 0 | 0 | 18 | 9 | 8 | 16 | 1 | 14 |
| A1 lin + v2 | 53 | 0 | 0 | 64 | 0 | 2 | 18 | 9 | 7 | 15 | 1 | 14 |
| A2 lin + leafy | 52 | 0 | 1 | 65 | 2 | 3 | 18 | 8 | 9 | 15 | 1 | 14 |
| A3 v2 + leafy | 52 | 0 | 1 | 66 | 2 | 2 | 18 | 8 | 9 | 16 | 1 | 14 |
| A4 root: leaf 1/2 | 52 | 0 | 1 | 65 | 2 | 3 | 18 | 8 | 9 | 15 | 1 | 14 |
| A5 lin + leafy + v2 | 52 | 0 | 1 | 65 | 2 | 3 | 18 | 8 | 9 | 15 | 1 | 14 |
| B Dirichlet 2 | 54 | 2 | 1 | 66 | 2 | 2 | 18 | 8 | 8 | 17 | 1 | 14 |
| B Dirichlet 5 | 54 | 2 | 1 | 67 | 2 | 1 | 18 | 8 | 9 | 17 | 1 | 14 |
| B Dirichlet 10 | 52 | 0 | 1 | 67 | 2 | 1 | 18 | 8 | 10 | 16 | 1 | 14 |
| B Dirichlet 20 | 52 | 0 | 1 | 67 | 2 | 1 | 18 | 8 | 10 | 16 | 1 | 14 |
| B Dirichlet 50 | 52 | 0 | 1 | 65 | 0 | 1 | 18 | 8 | 8 | 16 | 1 | 14 |
| D leafy x=2 | 52 | 0 | 1 | 66 | 2 | 2 | 18 | 8 | 9 | 16 | 1 | 14 |
| D leafy x=1 | 52 | 0 | 1 | 65 | 1 | 2 | 18 | 8 | 8 | 16 | 1 | 14 |
| D leafy x=4 | 53 | 1 | 1 | 66 | 3 | 3 | 18 | 9 | 9 | 15 | 1 | 14 |
| C one price t=0.5 | 53 | 1 | 1 | 66 | 1 | 1 | 18 | 8 | 8 | 16 | 2 | 14 |
| C one price t=1.5 | 53 | 0 | 0 | 65 | 0 | 1 | 18 | 9 | 7 | 16 | 1 | 14 |
| C one price t=2 | 53 | 0 | 0 | 65 | 0 | 1 | 18 | 9 | 7 | 16 | 1 | 14 |
| C one price t=3 | 54 | 1 | 0 | 67 | 2 | 1 | 18 | 9 | 8 | 17 | 1 | 14 |
| C t in .5,1,2 | 53 | 0 | 0 | 65 | 0 | 1 | 18 | 9 | 7 | 16 | 1 | 14 |
| C t in 1,2,3 | 53 | 0 | 0 | 65 | 0 | 1 | 18 | 9 | 7 | 16 | 1 | 14 |

- The largest net change is +1 of 120 in either column: chance.
- lin_odd does not improve under any candidate (9 of 17 with v2, 8 or 9 with the others). rational stays at 1 of 19 (2 with C, t = 0.5).
- **Ceiling (`ceiling`).** All 19 prices tuned on a random half of the draws (400 steps), then read on the other half, with the truth added: tuned half 36 -> 40, 29 -> 33, 34 -> 39 of 60; other half 30 -> 30, 37 -> 35, 32 -> 33 of 60. What tuning gains does not carry over. Hill climbing gives no guarantee of the true maximum.

## 5. Why
- A mixture can only help a truth that one of its parts prices well below v2. P_linear does that for linear graphs only, and v2 already recovers 18 of 20 sparse_lin draws; next to a nonlinear truth it makes the linear competitor cheaper, and A1 loses 2 with the truth added.
- v2's code is already full, so cheaper leaves mean dearer ops. The truth and its rival are built from the same kinds of symbols, so the median gap moves by less than 1 bit for most candidates, against a need of about 5.
- One equation has too few symbols to learn op prices from (B).
- What separates the truth is mostly its extra symbols. Paying for them takes more data, or outside knowledge of which forms are likely, not another generic price.

## Limits
- Rescoring cannot show what a search run under a new prior would find. "+ truth" bounds the recoveries from above, except where a search would find an exact form that is neither in v2's cache nor among the encodings of the truth.
- 120 draws cannot exclude a small effect: 3 gains of 120, the most seen, is compatible with a rate up to about 7%.
- Two mistakes of mine, both repaired: for a few minutes 8 runs shared the memory and two were killed (all unfinished runs were redone), and the dump crashed on 5 mult_log draws whose truth has a cheaper equivalent form (fixed and rerun).
