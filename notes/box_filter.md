# E1: interval-arithmetic filter on a declared box (`box_filter.py`, 23 lines; graph_eml.py unchanged)

**Verdict: not worth adding to the headline as an extrapolation fix.** The rule as briefed ("undefined or unbounded on the box") catches 1 of the 3 real blow-ups:
yacht improves from -30.5 to -0.86, which is still useless. naval and california are bounded on any finite box (exp of a finite sum), so the rule cannot see them.
A magnitude cap tight enough to act on them (10 sd) rejects 20 of 60 true structures and replaces 7 exactly recovered laws by wrong formulas.
The bare rule is cheap (< 10 ms) and rejected no well-defined truth, so it is usable as a **warning** ("this formula has a pole inside your box").

## Rule (fixed before any result, except cap1000)
- Method: interval arithmetic over the frozen equation \cite{keijzer2003interval}; bounds as shape constraints \cite{kronberger2022shape,bladek2019formal}.
- Box, from the training inputs only: [lo - r/2, hi + r/2] per input, r = its training range. An input of one sign keeps it (lo > 0: lower end max(lo - r/2, lo/2)). No y and no test row is used.
- Second box, real data only: the range of all inputs, test inputs included (transductive, no y).
- Pass iff mu is finite on the box and |mu - mean(y)| <= CAP sd(y), y = training targets. `finite`: CAP = inf (the brief's rule). `cap10`: 10 sd (E1's blow-up threshold).
  `cap1000`: **post hoc**, chosen after seeing that the widest well-defined truth spans 235 sd while naval and california span about 1e6 sd.
- If the MAP fails, report the best-scored cached structure that passes. The posterior and the search do not change.
- Soundness check: on 20,000 random trees, all 13,949 finite intervals contain every sampled value (`python box_test.py sound`).

## 1. Real blow-ups (refits reproduce the stored extrapolation R2 of results/real_paper.jsonl; widened box)
In-range R2 / extrapolation R2 / extrapolation rows with |error| > 10 sd(y):

| dataset | no filter | finite | cap10 | cap1000 (post hoc) |
|---|---|---|---|---|
| naval_propulsion_plant | 1.000 / -297.7 / 172 | not rejected | 0.162 / -7.8 / 0 | 1.000 / -467.8 / 172 |
| yacht | 0.954 / -30.5 / 44 | 0.960 / -0.86 / 22 | 0.958 / -0.66 / 21 | 0.960 / -0.86 / 22 |
| california_housing | 0.581 / -7.47 / 6 | not rejected | 0.570 / -7.28 / 6 | 0.576 / -6.36 / 5 |

- naval: cap10 removes the blow-up by discarding the fit (in-range R2 1.000 -> 0.162; lp 4984 -> 2419).
- california: with the transductive box, cap10 gives 0.534 / +0.385 / 0. With the widened box it does not help: only 71% of the extrapolation rows lie inside that box
  (naval 62%, yacht 100%). naval and yacht give the same picture with either box (yacht cap10: -0.86).

## 2. True structures wrongly rejected (20 classic laws, 1% noise, seed 0; 40 rand DEV draws, seeds 50000-50039)
All 60 true structures were written as graphs and fitted to the noiseless f (each asserted exact to 1e-6), so this does not depend on recovery.

| rule | classic | rand | why |
|---|---|---|---|
| finite | 1/20 | 1/40 | both are Doppler c/(c - v): a real pole inside the box, so a correct rejection |
| cap10 | 11/20 | 9/40 | 2 Doppler; 15 truths really exceed 10 sd on the box (products, powers, 1/x^2); 3 are loose bounds from repeated variables (Michaelis-Menten, competitive inhibition, Haldane) |
| cap1000 (post hoc) | 1/20 | 1/40 | Doppler only |

## 3. Effect on fitted models (39 of the 60 draws; 60 s cap per case)
| suite | fits | recovered | rejected by finite / cap10 (of these recovered) | median R2 in, extrap: no filter | cap10 |
|---|---|---|---|---|---|
| classic | 18 | 18 | 1 (1) / 7 (7) | 1.000, 1.000 | 1.000, 0.999 |
| rand | 21 | 11 | 0 / 5 (1) | 0.998, 0.963 | 0.998, 0.963 |

- finite rejects one MAP (Nernst, reported as ln(ln(x2/x3)) + ln(x1) under an exp top, undefined at x2 < x3). Its replacement extrapolates as well (0.9999).
- cap10 changes 12 reports: extrapolation R2 better in 4, worse in 7, same in 1. Worst: Snell 1.000 -> -13.6, Stefan-Boltzmann 1.000 -> -4.2. Best: 50038 -63.8 -> 0.43, 50025 -60.1 -> -6.1.
- cap1000 rejects the same single MAP as finite.
- Added time: median < 1 ms, max 0.3 s (naval, cap10), against fits of 15-240 s.

## Limits
- 21 of 60 draws have no fit: 20 hit the 60 s cap (mostly N = 1000 or p >= 50) and 1 crashed. Section 3 is therefore biased to small draws; section 2 covers all 60.
- Crash, for the graph_eml owner: seed 50013 (p = 100, N = 1000, poisson), `run` line 373: `max(l[0].st, *path, ...)` with an empty greedy path -> TypeError.
- Three real sets, chosen because they blow up. No claim about the other 25.
- The remaining failure is a wrong formula with finite values. That is a question of growth or uncertainty (ideas E3 \cite{li2019asymptotic}, E5), not of poles.

Reproduce: `python box_test.py real NAME`, `python box_test.py sim rand SEED`, `python box_test.py sim classic NAME`; rows in `results/box_filter.jsonl`. Citation keys: notes/ideas.bib on branch `ideas`.
`run_real.py`, `data_papers.py`, `data/papers/` tables and `results/real_paper.jsonl` are copied unchanged from paper-benchmarks c0799ca.
