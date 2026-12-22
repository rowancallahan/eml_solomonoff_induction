# Where v2's single equation predicts worse than the best package (branch mae-gap)

Rows: `results/grid_mae.jsonl` (branch grid-mae) plus the stored equations. Suites random, fair_term, new_forms, wide, nguyen, odd. Finished v2 runs only (574). No Operon rows; no PySR rows from wide and odd. No new searches: only refits of stored structures and of the truth. Per-run rows: `results/mae_gap.jsonl`; scripts: `mae_gap/gap*.py` (run from the repository root, in order).

**Reference.** For every run, the best package is the lowest error among all other methods on that run, per column. This is an oracle over up to 14 methods, so a gap against it is expected by selection alone; it is a list of places to look, not a score. Errors are those of `notes/grid_mae.md`, capped at 1.

**Clear gap**: v2's error above 0.01 and more than 1.5 times the best package's. 158 runs: 77 in-range, 138 in extrapolation. Total clear gap (sum of v2 minus best): 2.32 in-range, 21.9 in extrapolation. Ten runs with extrapolation error capped at 1 hold 8.6 of the 21.9.

## Classes

Order of assignment: exact; noise family chosen by the domain rule differs from the generating one; MAP roots are a strict subset of the truth's; then by the truth scored under v2's own model on the same data (stored `rand_diag` rows for random, fair_term, new_forms; scored here for nguyen, wide, odd).

| class | runs | in-range: runs, gap, share | extrapolation: runs, gap, share | suites |
|---|---|---|---|---|
| search miss: the truth scores higher than the MAP and was not found | 45 | 22, 0.81, 35% | 42, 8.76, 40% | fair_term 17, new_forms 17, wide 7, random 2, nguyen 2 |
| score prefers the shorter equation although the truth fits the training data better | 51 | 25, 0.66, 28% | 45, 5.27, 24% | fair_term 24, nguyen 14, random 7, new_forms 5, wide 1 |
| wrong noise family (lognormal chosen on normal noise, 10 of 11) | 11 | 7, 0.40, 17% | 10, 4.62, 21% | fair_term 8, random 3 |
| right equation, constants less precise | 37 | 16, 0.22, 9% | 28, 0.86, 4% | new_forms 13, random 9, nguyen 6, wide 4, odd 4, fair_term 1 |
| wrong form that fits the training data as well as the truth | 9 | 4, 0.13, 6% | 9, 1.97, 9% | fair_term 5, random 2, new_forms 1, odd 1 |
| weak term dropped | 5 | 3, 0.10, 4% | 4, 0.45, 2% | random 5 |
| other | 0 | | | |

- **Search misses are the largest class** (35% / 40%). New_forms holds 4.2 of the 8.8 in extrapolation: chirp `sin(c x^2)`, travelling wave, Lennard-Jones, norm in 3D, Breit-Wigner. The MAP there is a long sum (up to 7 roots) that fits in the box and fails outside it. On fair_term the truth is `law + x1`; 23 of the 45 MAPs have an exp top, which cannot hold the added term.
- **Shorter preferred** (28% / 24%): 22 runs are decided by the prior bits, 29 by the parameter cost. The truth costs 4 to 37 bits more. Nguyen polynomials (14 runs): `x^5 + ... + x` costs 24 bits and 3 parameters more than `sin(exp(x1)) + x1`. This is the model working as designed with N and noise as given; it is not a bug.
- **Wrong noise family**: on fair_term the data have normal noise and the rule picked lognormal in 8 gap runs. In 7 of them the truth also scores higher under the chosen family, so they are search misses as well; the class boundary is not sharp.
- **Right equation, constants** (37 runs, small share): the best package is BMS in 22. The truth has no offset or a coefficient of exactly 1 (`x1/x2`, `x1 x2 / x3^2`, `sqrt(x1)`, `sin(x1)`), and v2 always fits `a + b * root`.
- Misspecified noise (heteroscedastic, t3) is not a class of its own here: those runs fall under the classes above by what the equation is.

## Smallest changes

Nothing below was tuned. Only the first was measured.

1. **Drop the intercept of the reported equation when BIC prefers that** (linear coefficients refit, structure and inner constants unchanged, so exact recovery cannot change; about 3 lines after the MAP is chosen, one least-squares fit). Measured on all 325 finished v2 runs with normal noise and identity top: 171 drop it. Capped mean in-range 0.0161 -> 0.0154, extrapolation 0.0721 -> 0.0710. On the 224 exact runs: 0.0089 -> 0.0079 and 0.0252 -> 0.0236; among the 160 that drop it, in-range 47 better and 1 worse, extrapolation 45 better and 26 worse. Summed over runs that is 0.23 in-range and 0.36 in extrapolation, against clear gaps of 2.3 and 21.9. Small, safe in-range, mixed in extrapolation.
2. **Find the truth where it already scores higher** (45 runs, 35% / 40% of the gap). This changes which equation is reported, so it changes recovery, in the direction of more recoveries. It costs search time or a move, not a change of the model. Not measured here: it needs new searches. The speed runner's work covers the same runs.

What cannot be closed without touching recovery: the other 60% is the identity of the equation (score prefers the shorter form, wrong noise family, wrong form). Any fix there changes the reported equation. The noise rule on fair_term (17% / 21%) is the next candidate, but it needs the rule's two fits compared on those 8 runs, which was not done.

## Not done
- No check that the best package's equation would score higher than the MAP under v2's model: package equations are not encoded as v2 trees.
- The intercept test keeps inner constants fixed and covers normal noise with identity top only.
- Unfinished v2 runs (18 of 102 on random) are excluded by the brief.

## The noise rule on fair_term (`mae_gap/noise_rule.py`, refits only)

Lognormal was chosen on normal noise in 9 of 120 fair_term runs (y > 0 in 117). For each, the truth and both stored MAPs were scored under both families.

- **The comparison is fair in form.** The lognormal evidence carries the Jacobian (minus the sum of log y), both families use the same g-prior (g = N) and the same search settings.
- **In all 9 runs the normal fit also missed the truth.** The rule compared two wrong equations, and the lognormal chain's wrong equation scored 2 to 22 nats higher.
- **In 7 of the 9 the truth scores higher than both MAPs under normal noise** (Snell 2, I.6.2 2, Coulomb, projectile 2; by 14 to 106 nats over the normal MAP, 4 to 87 over the lognormal MAP). If the normal search finds it, the rule picks normal in 6 of them; in Snell seed 1 the truth scores 61.5 under normal and 64.0 under lognormal, so that one stays close.
- In 2 of the 9 (Bateman, Gaussian) the truth scores lower than the MAP under both families: a score loss, not a rule problem.
- So the rule itself is not the cause. This class is mostly search misses and should shrink when the search does.
