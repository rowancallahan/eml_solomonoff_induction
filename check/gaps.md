# Part 1: what notes/theory.md (e862dda) does not say
Written before any look at the code. Program: `check/blind.py` (numpy, 135 lines, no import from the repository).
What the text does fix: the pattern 2^-(K+1), K!, 4/5 : 1/5, the operator prices, w, the linear evidence. Proof that I read these as meant: all 12 numbers of 3 rows of the "smallest nest" table, the .66 bits and the 79% come out of blind.py to the printed digit.

| # | missing in the text | what blind.py does | blocks |
|---|---|---|---|
| G1 | **Prices of x, "1", pointer, constant (free and fraction), and the cost of a fraction (`rat_bits`).** Only x can be recovered, from v = .435 at w = .5: W0 = .115, 3.12 bits | x = 3.12; pointer 5.12 and constant 5.12 + log2(4/3) are GUESSES | every equation with a repeated part or a constant |
| G1b | Whether the printed price table is the whole dictionary. Its words and x sum to .53, the text says all symbols sum to 1: .47 is for things the text does not price | the 11 printed words | the space itself |
| G2 | Prices are printed to one decimal; the exact values are not given | half-integers + 2.12 | .02 bits per symbol |
| G3 | Pointers: to what (inputs too? constants?), obligatory or only if shorter, what exactly is counted ("unfinished parts too") | operator parts only, always used, open parts counted | repeated parts |
| G4 | "Equal functions, class a + b t": decided by algebra, or by values on the data, with which tolerance; two sets of terms with the same span: one hypothesis or two | values on the data, per term; spans not merged | sums over equations |
| G5 | **Noise families: neither listed nor defined.** Lognormal is never named; the Jacobian, the constant c0 and what d counts there are not stated; "their ratio is a convention" but the convention is not given | lognormal: ln y normal around ln(mean); shares only within one family | choice between families |
| G6 | Is "no term, exp output" still counted a second time? The text proposes to leave it out, and does not say if that was done | counted once | the empty equation (17% in case 1) |
| G7 | Exp output: the formula "of the linear case" with the misfit in y or in ln y; what if y <= 0; is the level positive | misfit in y, level > 0 | |
| G8 | Free constants: where they may stand, the 4 starts, whether d = terms + constants. With a missed optimum the program's evidence depends on the starts, so the text cannot reproduce it | c * t and c + t inside an operator, d = K + constants, own starts | all equations with a constant |
| G9 | "Finite on the box": which box (range of the data, wider?), when it is applied, on which scale; are inputs scaled first | finite on the rows | |
| G10 | RANK value; largest number of terms or symbols; what happens at K >= N - 1 | no limit | |
| G11 | Order of the roots ("sorted order") decides pointer prices; the order is not given | alphabetic | up to 1 nat |
| G12 | Reported equation: how constants are rounded, and the rule of the "intercept test" (which test, which threshold) | not done | part 3, the reported form |
| G13 | `linear_only` / "many small effects": a second model with its own prior; neither prior nor the rule that switches to it is on the page | not done | the reported model |
| G14 | The Poisson evidence is only in the code table: "BIC", no formula in the text; the link for linear output is not given | deviance / 2 + d/2 ln N, identity link | |

Weight: with G1 alone, nobody can recompute from the page the prior of any equation that holds a constant or repeats a part. Without them (plain dictionary words, each part once) the page is enough.
