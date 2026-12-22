# R1 selection rule (written before any of the data was opened; only names, row and column counts of the OpenML listing were seen)
**Part 1, regression.** Pool: the candidates below, taken from the OpenML listing (active, ARFF, no nominal column, no missing value, 200 <= N, inputs <= 50).
A candidate is on the list if its name points to measured or recorded quantities, it is not a known generator (Friedman, BNG, 2dplanes, mv, puma, kin, bank, Bayesian-network samples, ...),
and its source family has none of the 28 sets of results/real_paper.jsonl (branch paper-benchmarks).
Order: sha256 of the name. Go through the list and accept until 18 are taken. Reject only for: (a) N < 200, inputs > 50 or not numeric after loading; (b) target with < 20 distinct values or no default target;
(c) the description says simulated / generated, or gives no origin at all; (d) family already taken; (e) download fails; (f) an input is a copy or a one-variable function of the target (|rank correlation| > .999), or rows are > 50% duplicates.
Every rejection is listed with its letter in manifest_R1.json. At most 2000 rows (uniform draw, seed 940000 + index).
**Part 2, laws.** Real measurements with an accepted law, public file with a citable origin, units known, N >= 12, one set per law, all in the fixed list in real.py; a set is only dropped if its file is unreachable or N < 12.
**Splits** (3 per set, seeds 940000 + 10 * index + split). Main input: part 1, largest |rank correlation| with y among inputs with >= 10 distinct values; part 2, named by hand. Extrapolation set: the rows in the top 20% of the main input (same in the 3 splits).
The rest: 75% train, 25% in-range test at random. Methods see the train rows only.
**Metrics.** Test R^2, extrapolation R^2 (both against the measured y, mean of the evaluated set as reference), equation size (nodes), and for part 2 whether the accepted form is recovered:
the fitted equation equals the accepted form with free constants to a max error of 1% of the range of y over the train box (constants of the form refit to the equation). A failed or missing fit counts as R^2 = 0 and not recovered. Medians over sets of the per-set mean over splits.
