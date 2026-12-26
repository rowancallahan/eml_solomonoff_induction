# Part 4a: the text of notes/theory_pure.md (77b1524) against recomputation and program
`check/pure_text.py` (9 s, output pure_text.txt), `check/pure_blind.py` (output part4_page.txt).

**Holds**
| claim | test |
|---|---|
| End formula = `Model.lprior` | 3,000 random equations from the page's prices, 527 with a free number, 580 with a fraction, repeated parts, both tops: largest difference 1e-14 nats |
| The start sums to 1; tail 1 / sqrt(pi n) | recomputed to 20,000 nodes |
| Identity for L1 (rewards, repeated arguments) | 500 random nested spellings, equal to 4e-16; also by induction |
| Any reward makes the total infinite | proof followed: m = 1/2 + e m + m^2/2 has discriminant (1 - e)^2 - 1 < 0; also true for words of 0 or 2 arguments |
| L_end <= 2.42 L0 + 3.2 | proof followed; largest excess on a grid -.81 bits |
| Numbers of the tables (bits in eml; 8.66 K + .42; 7.66; 341; row of 1, 2, 3, 100 terms) | recomputed, equal |
| Theorems 1 to 4 | proofs followed, no error found. The closed form behind 3 and 4 equals its integral |
| Adaptive: at least 4/9 of today's prior; evidence with r | .4444; integral over s written out equals the formula to 1e-8 |

**Does not hold, or not as written**
1. **Step 2, the limit theorem is false as stated.** "Weights proportional to a continuous density f" need sum over i of f(i / n) to be finite. Counter-example: f with spikes of height 1 and width 4^-j at the integers j: continuous, finite integral, but the sum is infinite for every n. Repair: ask that f is also bounded by an integrable function that falls in |c| (true for normal, Cauchy, uniform).
2. **"Too low, never too high" (step 1) is false for the program's prior.** K! times the price of the sorted order can exceed the sum over the orders when a part is shared: by up to 1.50 times (.4 nats) in my sample of pairs. For the same reason the [T] "K! * product <= (sum of 2^-L)^K" does not cover equations with pointers, so "all p(G) together sum to at most 1" is not proved for the program's prior. No violation of the total was found or searched for; the slack (.35 without, .92 with pointers) makes one unlikely.
3. **"Networks are evaluated in complex numbers": the program does not.** model.py uses real numbers. x1 - x2 written in pure eml at x1 = -2, x2 = 1: complex -3, `model.ev` nan, the word `sub` -3. So a pure network and its word have different evidence in the program wherever ln meets a negative number: words are not only shorter spellings there. "Every pure network is still possible" holds for the prior, not for the evidence.
4. **Step 4, "only the shortest is kept":** true for terms without free number. `no term, exp output`, sin(c + x) beside cos(c + x), and a fraction beside a free number are kept twice. The sum is then nearer to the theorem, but the share printed for one form is too small.
5. **`linear_only`, all inputs: not quite the adaptive coefficient prior.** The code has variance r (N - 1) / (N p), the page r / p: .017 nats at 10 rows, .002 at 200.

**Missing in "What the path does not reach"**
- Real instead of complex numbers (3).
- Missed optima with free numbers (4 starts; 6% of my equations by more than 1 nat, part 2).
- Refusals: columns above 1e12, two columns alike to 1e-5, counts or ln y with a fitted negative mean (part 2).
- exp on top is never proposed when at most half of y is positive (a rule of the search).
- The networks of the words are not on the page, only their sizes: a reader cannot rebuild the "bits in eml". "Parts so far" counts operators only, not inputs: not said.
- 1 / s: the code has d(s^2) / s^2, twice that; matters only between counts and the other families.

## Second round, c84c5d2 (answers of the author; `pure_text2.py`)
All five points and the missing items are in the text now, as written above. Tested again from the new text:
- Networks of the 13 words, rebuilt from the page's formulas: nodes, bits for 3 and 100 inputs and values (5 points, also negative arguments) all equal.
- Evidence formulas with their constants, three noise models: 23 of 24 equations equal to 1e-5 nats; the 24th is refused by the program although a fit exists (part2.md, mismatch 4). The page says a missed optimum makes the evidence "too low"; it can also make it 0.
- Prices: as before (3,000 equations, 1e-14 nats). Still thin, as the author says: rounding of constants, the 4 starts, the text order.

## Third round, e5cda9e: the total of the prior with shared parts (`total.py`)
- **The proof that it is finite holds.** Sorted sequences are part of all sequences, these sum to at most 1 for each K, so sets of K terms hold at most K!; K <= N - 1. "Written once, pointed to equally often in any order": 0 exceptions in 3,000 lists, all orders.
- **The estimate is slightly low.** `check_sum.py` draws positive fractions only (list RAT; a negative one ends the draw with weight 0). With both signs: .680, .717, .732 for 1, 5, 100 inputs (error .001; 8 x 120,000 draws each, own estimator) instead of .677, .712, .727. Without negative fractions mine gives .677, .713, .728, the page's values within about 2 errors. The conclusion does not change: far below 1, not proved (single weights up to 440 were drawn, so the stated error is itself optimistic).
