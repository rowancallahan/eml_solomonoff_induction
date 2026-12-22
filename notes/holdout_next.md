# Next holdouts: H1, H2, H3 (equations) and R1 (real data)
**Rule.** A batch is run ONCE, for the frozen model and all packages together, and only when session_01MfKuVZrKHUvzDFYdC6zBj7 says so. Afterwards it is development data and the next batch takes over.
Until then nobody who works on the method reads `holdout_next/forms.py`, `plan.json`, `manifest_*.json`, `srbench_eqs.json`, `real.py` or the arrays. Reading a batch's forms or data opens it. No method or package has been run on any of it.
Sealed means: any change of a manifest changes its sha256 (table below) and voids the batch.
`forms.py` holds the forms of all three batches: open a batch through `gen.py data H1`, not by reading that file.

| batch | datasets | seeds | manifest sha256 |
|---|---|---|---|
| H1 | 120 (40 forms x 3) | 910,000+ | `7321922a3485463d733d927d7f8be8559d4e4790108e7fd645c83702c70d63b3` |
| H2 | 120 (40 forms x 3) | 920,000+ | `ecbfd638424b740c76336dfd7df9f859992997b4fe04c0b88c08879fb40716f9` |
| H3 | 120 (40 forms x 3) | 930,000+ | `fd3c9a1dd960d8dad6d86e7a998f7e182cb0c9ee543b7032feceb2e4fd606ec7` |
| R1 | 28 (18 regression, 10 laws) | 940,000+ | `4c6b4f96989366abfaa3450fdca83d95941f3d21df41cb86892ff84d47acb854` |
| C1 | 189 (A 100, B 80, C 9) | 941,000-945,999 | `44e7aed8a967013009f348d23eaa9b9dc843404ff141cec674e93de89daec2cb` |

Check: `cd holdout_next; python gen.py check H1 H2 H3; python real.py check` (numpy 2.5.3; `real.py fetch` first to rebuild R1 from the raw files, otherwise only the sealed arrays are verified).
Open: `python gen.py data H1` writes `data/holdout_next/H1/<seed>.npz` with X, y (train), Xt, ft (2000 points in the box, noiseless), Xe, fe (1000 points, each input in the 25% of its range above the box, less if a physical limit is nearer).

## H1-H3
- 40 forms per batch, 3 seeds each (seed = base + 10 * form + s). Allocation to batches is random within strata (`plan.py`), so the batches have the same make-up.
- Forms come from published laws with a source per form (`forms.py`), not from our operator list. The citations are from memory: 15 of the 16 biomedical ones looked up in PubMed matched, 1 had no match, the others were not looked up. A wrong volume or page is possible.
- `kind`: plain, linear (law plus ordinary linear terms; for 7 of the 30 forms the linear terms are ours, not the source's, marked in `source`), irrelevant (2-7 extra inputs, columns shuffled).
- `cls`: `in` = + - * / integer powers sqrt exp log sin cos; `hard` = non-integer or variable exponent (pow), tanh / cosh / coth (hyp): expressible, but only through longer trees; `outside` = erf, arcs, Bessel, exponential integral (spec) and piecewise (pw). `in` says which operators occur, not that the form is easy.
- Drawn per dataset from its seed: N in {50, 200, 1000}, SNR = sd(f) / sd(noise) in {2, 5, 10, 50}, noise normal / lognormal / Poisson (the last two only where f > 0; Poisson is scaled so that var(f) / mean(f) = SNR^2), constants log-uniform in published ranges, 5 digits.
- Metrics, fixed now: strict recovery (structure refit to ft, max error < 1e-6), numeric recovery (max error on Xt < 1% of max |ft|), R^2 on Xt, R^2 on Xe, equation size; medians and rates per cls and kind; intervals by form (the 3 seeds of a form are not independent). A failed or missing fit counts as not recovered and R^2 = 0.
### Overlap check (`overlap.py`)
A form counts as overlapping if a + b g equals it to 1e-5 of its range for some choice of ALL constants, input scales and input order of a reference g. References: bench_classic.T, new_forms.py, bench_wide, the 41 equations of the frozen holdout, the 133 SRBench problems, Nguyen 1-12, the odd terms of bench_rand, the ODE sets of paper_benchmarks, and all other candidate forms.
References with more inputs than the form were also tried with the extra inputs frozen to constants. `pairs.py` is the final pass: all pairs of equal input number and forms against forms with frozen inputs (5 starts, both directions, on the pool of `pool.json` plus the seven forms dropped after it), then references with frozen inputs for the 120 chosen forms (13,497 pairs, 2 starts, after a first pass with other starts). No overlap is left; 140 of 234 candidates remained in the pool, most of the others were dropped for an overlap. The passes with new random starts found a few overlaps that an earlier pass had missed, so the miss rate of a single pass is not zero.
Limits: the search is a multi-start fit, so a missed overlap is possible; at most 130 input assignments per pair; "law + linear terms" was compared as a whole; near-equal curves (error 1e-5 to 1e-2) are common for one-input forms and are allowed.

## R1
- Selection rule `R1_RULE.md`, committed (3c5e0ca) before any data was opened. 18 regression sets (14 candidates rejected, reasons in the manifest) and 10 sets of measurements with an accepted law.
- Sealed arrays in `data/holdout_next/R1`: X, y, split (3 x n; 0 train, 1 in-range test, 2 extrapolation = top 20% of the main input). Metrics and splits as in `R1_RULE.md`.
- Known weaknesses: (1) for the exoplanet set many semi-major axes were derived with the law itself; (2) the law sets are small (12-176 rows, exoplanets 2267) and famous, so a package or language model may know them; (3) in three regression sets the inputs nearly determine the target: R1_05 and R1_13 by an arithmetic identity (holds for > 99% and 96% of the rows), R1_09 by one input with |rank correlation| .991. They were kept, because the rule was fixed.
  Correction: an earlier version of this note counted R1_11 (a second plant output as input) instead of R1_09; measured, its largest |rank correlation| is only .76. The next highest set after these three is .92.
  (4) some sets are in the CTR23 / PMLB lists that `data_papers.py` can load; none of the 28 sets in real_paper.jsonl is included, and no set name was found in results/ of any branch; (5) three law forms (power law, saturation, bi-exponential) are of a type also used in development: the data are new, not the forms.
- Not available, hosts blocked by the network policy: exoplanetarchive.ipac.caltech.edu, ssd.jpl.nasa.gov, www.nist.gov / www.itl.nist.gov / webbook.nist.gov / physics.nist.gov, www.nndc.bnl.gov (decay data), gml.noaa.gov, zenodo.org, datadryad.org, figshare.com, cran.r-project.org, vincentarelbundock.github.io, lib.stat.cmu.edu, data.nasa.gov, esapubs.org, en.wikipedia.org, openml.org (www.openml.org works). So there is no radioactive-decay, cooling or measured-gas set.
### Reporting rules (fixed before any run; the data are unchanged)
1. Law sets and regression sets are reported apart, never pooled into one number.
2. The partly circular law set (R1_18) is reported on its own line and left out of the headline count: accepted laws recovered out of 9, not 10.
3. R1_05, R1_09 and R1_13 stay in, but every regression summary is shown twice: all 18 sets, and the 15 without them.

## C1, core batch (linear regression, products and polynomials, real data with p > n)
Same opening rule. Its files are apart, in `holdout_core/`, so opening C1 does not expose H1-H3 or R1, nor the other way round. Do not read `holdout_core/c1.py` or `manifest_C1.json` before C1 is opened; `C1_RULE.md` is the written rule and has the factor grid and the metrics.
Check: `cd holdout_core; python c1.py fetch; python c1.py check` (needs the raw files, 11 downloads, about 8 MB, and the package rdata). Open: `python c1.py data` writes `data/holdout_next/C1/*.npz`.
- Part A: 100 sets, 75 with p > n, 18 dense, 15 with no signal, 24 on real predictor matrices. Part B: 80 sets, 10 families x 8. Part C: 9 real sets, 3 splits each; 1 candidate rejected (p <= n).
- SNR is var(f) / var(noise) here, not sd / sd as in H1-H3.
- Seeds start at 941,000 because R1 uses 940,000-940,279.
- Known weaknesses: (1) core_linear.py and core_poly.py were not read, so a shared design, form or real dataset with them is possible and not checked; no part C set was found by name on any other branch; (2) part B has common forms on purpose, so it tests new draws, not new forms; (3) five of the six real matrices of part A are also the inputs of a part C set, with another outcome;
  (4) small real sets: three part C sets have < 75 rows, and part A test sets on two expression matrices and one spectra set have 20-22 rows, so single ratios are noisy; (5) heavy tails and small test sets make the realised test SNR differ from the nominal one (80% of the sets within a factor .8-1.35).
