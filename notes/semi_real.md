# Semi-synthetic sets: real inputs, planted law, real noise (written before any fit)

`semi_real.py`. **Tables**: the 39 measured development sets (the 10 simulated older ones are out). 70% of the rows to fit, 30% held out; error against the noiseless law.
**Law**: the auditor's family (kinds, shares, effect sizes .1 to 1 sd, noise .1 / .3 / 1 of the law's sd), its inputs drawn among the real columns. Changes that real columns force: curved terms only on inputs with 10 or more values; log and ratio only where the inputs are positive; sin and cos on the input / sd; no input that is constant on 98% of the rows.
**Detectable**: as in the family, but only the part of a term counts that the other terms and a straight line in its own inputs do not explain (on a narrow real range a log is a line).
**Noise, 4 arms on the same table, rows, law and variance** (donor = another measured set with >= 200 rows and >= 20 distinct y; its held-out residuals, each fold scaled to sd 1):
1. normal; 2. shape: boosting's residuals, shuffled; 3. shape_ours: our own equation's residuals of the same donor, shuffled (control: boosting's lack of fit); 4. shape_uneven: boosting's residuals drawn by rank, so that uneven variance along the prediction is kept.
2 against 1 is the price of the tails, 4 against 2 that of uneven variance.

**What is fitted**: a331ec8 as on the real sets (normal, and lognormal if y > 0; the higher evidence counts), 120 reference seconds. 4 laws per table: 156 laws x 4 arms = 624 fits.
**Measures**: right terms (family_grade.py); detectable terms MISSED and wrong terms ADDED, counted apart; error in range. Second look: a wrong term whose inputs all correlate above .95 with a true input is counted as "neighbour". Unit = table (mean over its laws).

**Mark for a t noise model, fixed now.** It is worth building only if, for arm 2 AND arm 3 against arm 1, the loss is at least 3 of 100 in right terms or .01 in error (median) with the 80% interval above 0. If only arm 2 shows it, it is boosting's lack of fit and nothing is built. The same rule for 4 against 2 decides on a variance model. "10% of our gap to the leader" is not used: no rival is run here.
With 39 tables the interval of right terms will be about +-5 points, so a loss of 3 can stay open; open means nothing is built.

**After building it, before counted fits.** 25 of the 39 tables can be donors (the others have < 200 rows or < 20 distinct y). Rehearsal draws (base 0, not counted): median excess kurtosis of the noise 0, 3.3, 2.9, 2.7 in arms 1 to 4; about three quarters of the linear and 60% of the curved terms are detectable. y is positive in only 3% of the laws, so the lognormal fit is hardly ever tried here, while on real sets it absorbs much of the uneven variance: arm 4 is therefore a harder case than real data.
Missed and added terms are described with an amount of .05 terms per law; they carry no mark.
Runner: `semi_run.py`. Rehearsal: 3 fits, 62 to 103 s each under load; estimate 624 x 80 s / 4 = 3.5 hours.
**Split of the work**: 37 tables (592 fits) go to two hosts by table, all laws and arms of a table on one host, balanced by our times on the real sets. runner-1: `Acute_Myeloid_Leukemia Mercedes_Benz_Greener_Manufacturing QSAR-TID-8 ames_housing analcatdata_olympic2000 ctr23_QSAR_fish_toxicity ctr23_airfoil_self_noise ctr23_california_housing ctr23_forest_fires ctr23_physiochemical_protein ctr23_white_wine fiat-500 mu284 plasma_retinol pmlb_1028_SWD pmlb_1030_ERA pmlb_547_no2 tpod wheat_quality`; runner-2: `HousePrices QSAR-TID-10811 bristle3 cellulose ctr23_abalone ctr23_concrete_compressive_strength ctr23_cpu_activity ctr23_red_wine ctr23_space_ga newton_hema nutrimouse pmlb_1027_ESL pmlb_574_house_16H pollution riboflavin sensory tecator visualizing_soil`. uci_auto_mpg and uci_yacht (8 laws, 32 fits) are fitted on this host: both files were downloaded here from archive.ics.uci.edu on 23 December, 03:51 UTC, when this network still allowed it, and match the hashes in data/papers/manifest.json; the site is refused on both hosts now. No files were copied between hosts.

**Settled before the first counted fit, after the auditor's reading (grid-audit 503ee68).**
- Seeds: SEMI_BASE = 842,000 (842,000-842,623), development. 847,000-847,623 is reserved and sealed; `semi_real.py` refuses it.
- The mark above decides only what is worth BUILDING. Nothing is adopted by it: a t model built from it must later pass the rule in force for choosing between our versions.
- Donors are shared (25 donors, 156 laws): the report shows the loss per donor and the result without the donor of the largest influence. No new mark.
- "Detectable" uses normal theory in every arm: fine for the comparison, but missed terms in arms 2 to 4 are not an absolute rate.
- A failed fit counts as error 1 and no right term; its table stays in.

**Written after the fits, before any grade was seen.** The report stopped on law 118 (HousePrices): a planted product of two rare 0/1 columns is constant on the held-out rows, so whether it was found cannot be graded. A flaw of the generator: my check for nearly constant inputs looked at single columns, not at products. The same holds for laws 3 (QSAR-TID-10811) and 80 (Mercedes). Rule: a law with a term that is constant on the grading rows leaves all four arms; it looks at the law only, not at the fits. 153 laws remain. Second table with only law 118 left out (env KEEP=1).

## Result (624 fits, all finished; 153 laws on 39 tables counted)

**SUPERSEDED: do not quote any number of this section. Exact copies of an input were graded as wrong; the valid numbers are under CORRECTION below.**

612 fits, 153 complete laws on 39 tables

| arm | right | missed | added | neighbour | mse | failed |
|---|---|---|---|---|---|---|
| normal | 0.634 | 0.464 | 0.471 | 0.144 | 0.064 | 0.000 |
| shape | 0.595 | 0.503 | 0.510 | 0.170 | 0.057 | 0.000 |
| shape_ours | 0.575 | 0.471 | 0.510 | 0.157 | 0.062 | 0.000 |
| shape_uneven | 0.556 | 0.582 | 0.641 | 0.163 | 0.076 | 0.000 |

| loss (positive = worse than the base arm), unit = table | median | 95% interval | 80% interval | P(more than the amount (.03 right, .01 error)) | verdict |
|---|---|---|---|---|---|
| shape against normal: right | +0.037 | -0.018 to +0.102 | +0.001 to +0.078 | 0.60 | LOSS |
| shape against normal: mse | -0.007 | -0.024 to +0.001 | -0.017 to -0.001 | 0.00 | no loss shown |
| shape against normal: missed | +0.033 | -0.046 to +0.141 | -0.020 to +0.098 | 0.35 | no mark |
| shape against normal: added | +0.035 | -0.049 to +0.144 | -0.020 to +0.102 | 0.38 | no mark |
| shape_ours against normal: right | +0.056 | +0.007 to +0.121 | +0.023 to +0.095 | 0.84 | LOSS |
| shape_ours against normal: mse | -0.003 | -0.021 to +0.014 | -0.014 to +0.007 | 0.06 | no loss shown |
| shape_ours against normal: missed | +0.003 | -0.086 to +0.107 | -0.056 to +0.068 | 0.17 | no mark |
| shape_ours against normal: added | +0.044 | -0.072 to +0.150 | -0.028 to +0.112 | 0.45 | no mark |
| shape_uneven against shape: right | +0.037 | -0.014 to +0.100 | +0.003 to +0.075 | 0.60 | LOSS |
| shape_uneven against shape: mse | +0.021 | -0.008 to +0.046 | +0.004 to +0.036 | 0.81 | LOSS |
| shape_uneven against shape: missed | +0.080 | -0.023 to +0.176 | +0.016 to +0.141 | 0.73 | no mark |
| shape_uneven against shape: added | +0.116 | +0.005 to +0.322 | +0.039 to +0.231 | 0.86 | no mark |

With 155 laws (KEEP=1) every verdict is the same.

- **Mark for a t noise model: met narrowly, rests on one donor (fiat-500); on hold.** Right terms fall by 3.7 of 100 with boosting's residuals (80% +0.1 to +7.8; 95% crosses 0) and by 5.6 with our own (80% +2.3 to +9.5; 95% +0.7 to +12.1). Without the donor fiat-500 the first is +2.5 (-1.1 to +6.3) and would not meet it.
- The prediction error does not suffer from the tails (-.007, -.003): what is lost is terms, not prediction.
- **Mark for a variance model: met, narrowly**, in right terms (+3.7, 80% +0.3 to +7.5) and in error (+.021, 80% +.004 to +.036). Without ames_housing as a donor the error is +.013 (-.007 to +.026). Arm 4 is harder than real data, since the lognormal fit is hardly ever possible here.
- Uneven variance adds .12 wrong terms per law (95% +.005 to +.32).
- [superseded] Even with normal noise only 63% of the 153 laws (3 of 156 removed by the rule on ungradeable terms) have all right terms on real inputs: .46 detectable terms missed and .47 wrong ones added per law. That is a larger loss than the noise shape causes.
- The mark decides what is worth building, nothing more.

## Why 37% of the laws are not fully right with normal noise (semi_cause.py, results/semi/cause.json; no new fits)

**SUPERSEDED: do not quote any number of this section. Exact copies of an input were graded as wrong; the valid numbers are under CORRECTION below.**

153 of 156 laws; 3 removed in all arms by the rule above (a planted term constant on the grading rows). For each law the best right graph (all detectable planted terms, plus undetectable ones that raise the score) is scored by our own model and compared with the stored answer. 97 laws right, 56 not.

| cause | laws of 56 |
|---|---|
| search: the right graph scores higher (> .5 nats) | 4 |
| evidence: the answer scores as high or higher | 52 |
| - missed term replaced by another form of the same input | 15 |
| - missed term replaced by a stand-in, abs(r) > .8 | 10 |
| - missed term simply absent | 11 |
| - all detectable terms found, a wrong one added | 16 |

- In all 16 laws of the last line at least one planted term is undetectable and left out; the added term may stand for it (not tested).
- [superseded] The right graph is within 3 nats of the answer in 22 of the 52 laws, within 5 in 34, within 10 in 46. Our single equation hides near ties.
- [superseded] Share missed by the t-value of a detectable term: below 6: 45%, 6 to 10: 31%, 10 to 20: 11%, above 20: 5%. By the largest correlation with another input: below .5: 8%, .5 to .95: about 18%, above .95: 30%.
- The two large search failures: Acute_Myeloid_Leukemia (4,251 inputs, 43 terms, 51 nats) and space_ga (a cosine, 60 nats).
- [superseded] Wide tables: 46% of the laws right (46 laws), others 71% (107).
- [superseded] The evidence contains fit and price together; how much of the 52 is price is not split here, because the rows do not hold the answer's prior.

**Planned, not run**: the same laws on the same tables with every column permuted on its own: margins kept (so log and ratio stay possible), correlation gone. Its loss against arm 1 is the price of correlation. 156 fits, about 1 hour on a host.

### Tables

153 laws, 56 not right: {'model': 43, 'search': 4, 'tie': 9} | score gap of the right ones: [-0.  0.  0.]
search nats, quartiles [ 0.9  2.8 27.2 53.3 60.4]
model nats, quartiles [-29.4  -6.8  -4.5  -2.   -0.7]

| kind | detectable | missed | missed in search laws | in model laws | median largest correlation of its inputs: missed | found |
|---|---|---|---|---|---|---|
| lin | 370 | 46 (12%) | 14 | 27 | 0.79 | 0.57 |
| inter | 45 | 6 (13%) | 1 | 4 | 0.75 | 0.68 |
| square | 14 | 5 (36%) | 0 | 5 | 0.75 | 0.85 |
| cube | 1 | 1 (100%) | 0 | 1 | 0.03 | nan |
| ratio | 5 | 3 (60%) | 2 | 1 | 0.88 | 0.61 |
| log | 9 | 3 (33%) | 0 | 3 | 0.06 | 0.47 |
| sin | 10 | 3 (30%) | 0 | 3 | 0.70 | 0.35 |
| cos | 8 | 4 (50%) | 1 | 3 | 0.70 | 0.40 |

| largest correlation of the term's inputs with another input | detectable | missed |
|---|---|---|
| 0 to 0.5 | 187 | 8% |
| 0.5 to 0.8 | 155 | 18% |
| 0.8 to 0.95 | 63 | 17% |
| 0.95 to 1.01 | 57 | 30% |

| missed terms | search | tie | model | median t |
|---|---|---|---|---|
| nothing, t < 10 | 12 | 1 | 10 | 6.8 |
| nothing, t >= 10 | 0 | 0 | 7 | 15.7 |
| same inputs, other form | 3 | 1 | 22 | 7.6 |
| stand-in, |r| > .8 | 3 | 4 | 8 | 11.9 |

| wrong added terms | search | tie | model |
|---|---|---|---|
| extra form of a found input | 0 | 0 | 16 |
| extra input | 6 | 4 | 11 |
| for a missed term: same input | 6 | 1 | 16 |
| for a missed term: |r| > .8 | 3 | 4 | 7 |

## Price against fit in the 52 laws, and w = 1/2: comparisons of two stored graphs, not a recovery rate (semi_w.py, results/semi/w.json)

**SUPERSEDED: do not quote any number of this section. Exact copies of an input were graded as wrong; the valid numbers are under CORRECTION below.**

The rows hold equations, not graphs; each graph was rebuilt from its equation and accepted only if it gives the stored score to .02 nats: 55 of the 56 wrong ones, 95 of the 97 right ones. w = prior share of plain inputs among the roots (.115 now). 1/2 makes each plain input 1.47 nats cheaper and each other root .57 dearer.

Right graph minus our answer, 51 laws (percentiles 10, 25, 50, 75, 90): fit -6.2, -2.3, -.5, 1.2, 3.0; price -9.2, -5.6, -2.9, 0, 3.5; sum -12.4, -6.1, -3.3, -1.0, -.1.
- The data (fit) are for the right graph or neutral in 22 laws; in 18 the price alone outweighs a better fit. In 29 the fit itself is against the right graph, in 9 of them the price too. Exact ties: 4.
- At w = 1/2 the right graph beats our answer in 6 of the 51 (now 0): 842236, 842332, 842572, 842040, 842352, 842540. In 15 of the 51 w = 1/2 moves the balance further away from the right graph.
- Right laws: only 33 of the 95 rebuilt have a different graph stored from another noise arm. Another graph wins in 2 now (842064, 842072, by .6 and .8 nats: small search misses) and in 2 at w = 1/2 (842172, 842576), not the same laws.
- Limits: a third graph may win at w = 1/2; right laws were tested against few alternatives, so 2 is a lower bound of the losses.

## Columns permuted one by one: reading, written before the run

Same laws, same absolute noise, 156 fits (PERMUTE=1); every column permuted on its own within the fitted and within the held-out rows. The median largest correlation of an input falls from .60 to .08. Compared with the normal arm on the same 153 laws, unit = table.
- Correlation matters for recovery if right terms rise by at least 3 of 100 (median) with the 80% interval above 0. The share of the 37% that disappears is the share due to correlation.
- More terms are detectable without correlation (556 against 475 of 797), which makes "all right" harder. So a second number, fixed now: the share missed among terms detectable in BOTH versions.
- What stays wrong with permuted columns is due to strength, price and form, and is split by semi_cause.py as before.
- The normal arm was fitted on two other hosts and this one here, both at 120 reference seconds; search was the reason in only 4 of 56 laws.

## CORRECTION: identical columns (this section replaces the numbers above; written before any row of the permuted run was graded)

Some tables hold two columns that are exact linear copies (sensory, bristle3, Mercedes: abs(r) = 1). No data can tell them apart, but the grader counted the copy as a wrong input. Now a copy of a planted input is written as that input before grading, in all arms (`same` in semi_run.py). 25 of 612 equations hold a copy; 16 change from wrong to right (normal 3, shape 4, shape_ours 5, shape_uneven 4). Errors do not change.

- **The mark for a t noise model is NO LONGER met**: boosting's residuals cost +.029 right terms (80% -.010 to +.071), below 3 of 100 and with 0 inside; our own residuals +.041 (+.007 to +.082). Both were required. It was met narrowly before; now nothing is to be built.
- Variance model: mark still met, +.039 right terms (80% +.003 to +.080), error +.021 (+.004 to +.036); without the donor ames_housing the error is +.013 (-.007 to +.026).
- Normal noise: 100 of 153 laws right (65%), 53 not: search 4; evidence 49 = other form of the same input 16, stand-in with abs(r) > .8 6, term absent 11, wrong term added only 16. Right graph within 3 / 5 / 10 nats: 19 / 31 / 43 of 49. Laws right: 48% on wide tables, 73% on the others. Missed when an input has another above .95: 23% (30% before).
- Price against fit, 48 of the 49 rebuilt: medians fit -.6, price -3.2, sum -3.7. The fit is for the right graph or neutral in 19; in 18 the price alone outweighs a better fit; in 29 the fit is against it, in 9 the price too.
- w = 1/2, two-graph comparison: the right graph wins in 6 of 48 (now 0), the same six laws as above; in 15 of 48 w = 1/2 moves away from it. Of 98 rebuilt right laws 34 have a different stored graph; it wins in 2 now and in 2 others at w = 1/2.
- The permuted run is read against these 100 of 153.

612 fits, 153 complete laws on 39 tables

| arm | right | missed | added | neighbour | mse | failed |
|---|---|---|---|---|---|---|
| normal | 0.654 | 0.438 | 0.444 | 0.118 | 0.064 | 0.000 |
| shape | 0.621 | 0.464 | 0.471 | 0.131 | 0.057 | 0.000 |
| shape_ours | 0.608 | 0.418 | 0.451 | 0.098 | 0.062 | 0.000 |
| shape_uneven | 0.582 | 0.536 | 0.588 | 0.111 | 0.076 | 0.000 |

| loss (positive = worse than the base arm), unit = table | median | 95% interval | 80% interval | P(more than the amount (.03 right, .01 error)) | verdict |
|---|---|---|---|---|---|
| shape against normal: right | +0.029 | -0.030 to +0.095 | -0.010 to +0.071 | 0.49 | no loss shown |
| shape against normal: mse | -0.007 | -0.024 to +0.001 | -0.017 to -0.001 | 0.00 | no loss shown |
| shape against normal: missed | +0.018 | -0.082 to +0.131 | -0.045 to +0.086 | 0.26 | no mark |
| shape against normal: added | +0.019 | -0.073 to +0.127 | -0.040 to +0.086 | 0.27 | no mark |
| shape_ours against normal: right | +0.041 | -0.011 to +0.108 | +0.007 to +0.082 | 0.65 | LOSS |
| shape_ours against normal: mse | -0.003 | -0.021 to +0.014 | -0.014 to +0.007 | 0.06 | no loss shown |
| shape_ours against normal: missed | -0.025 | -0.135 to +0.086 | -0.095 to +0.045 | 0.09 | no mark |
| shape_ours against normal: added | +0.008 | -0.114 to +0.120 | -0.069 to +0.080 | 0.23 | no mark |
| shape_uneven against shape: right | +0.039 | -0.016 to +0.105 | +0.003 to +0.080 | 0.62 | LOSS |
| shape_uneven against shape: mse | +0.021 | -0.008 to +0.046 | +0.004 to +0.036 | 0.81 | LOSS |
| shape_uneven against shape: missed | +0.075 | -0.034 to +0.180 | +0.006 to +0.142 | 0.68 | no mark |
| shape_uneven against shape: added | +0.106 | -0.013 to +0.315 | +0.025 to +0.223 | 0.81 | no mark |


| kind | detectable | missed | missed in search laws | in model laws | median largest correlation of its inputs: missed | found |
|---|---|---|---|---|---|---|
| lin | 370 | 42 (11%) | 13 | 27 | 0.77 | 0.58 |
| inter | 45 | 6 (13%) | 1 | 4 | 0.75 | 0.68 |
| square | 14 | 5 (36%) | 0 | 5 | 0.75 | 0.85 |
| cube | 1 | 1 (100%) | 0 | 1 | 0.03 | nan |
| ratio | 5 | 3 (60%) | 2 | 1 | 0.88 | 0.61 |
| log | 9 | 3 (33%) | 0 | 3 | 0.06 | 0.47 |
| sin | 10 | 3 (30%) | 0 | 3 | 0.70 | 0.35 |
| cos | 8 | 4 (50%) | 1 | 3 | 0.70 | 0.40 |

| largest correlation of the term's inputs with another input | detectable | missed |
|---|---|---|
| 0 to 0.5 | 187 | 8% |
| 0.5 to 0.8 | 155 | 18% |
| 0.8 to 0.95 | 63 | 17% |
| 0.95 to 1.01 | 57 | 23% |

| missed terms | search | tie | model | median t |
|---|---|---|---|---|
| nothing, t < 10 | 12 | 1 | 10 | 6.8 |
| nothing, t >= 10 | 0 | 0 | 7 | 15.7 |
| same inputs, other form | 3 | 1 | 23 | 7.7 |
| stand-in, |r| > .8 | 2 | 1 | 7 | 6.5 |

| wrong added terms | search | tie | model |
|---|---|---|---|
| extra form of a found input | 0 | 0 | 16 |
| extra input | 6 | 4 | 12 |
| for a missed term: same input | 6 | 1 | 17 |
| for a missed term: |r| > .8 | 2 | 1 | 6 |

## Near ties: what a report could look like (text only, no code; the owner decides)

Rule for the two examples: the first law in seed order of each type within 3 nats whose missed term is a single input and no exact copy. "Odds" compare two graphs only, exp(nats).

**Same input, other form** (842236, fiat-500, 1,050 rows, planted: linear in x2):
> y = .0475 sqrt(x2) + 1.57e-10 x3^2 - 1.62e-5 x3 x4 - 1.25
> Inputs x2, x3 and x4 are used. The form in x2 is not settled: sqrt(x2) is preferred to x2 by 3.7 to 1. Read it as "rises with x2", not as a square root.

**Stand-in** (842084, mu284, 198 rows, planted: x2):
> y = .00494 x1 - .00897 x3 - .372 x9 + 1.90
> x3 can be exchanged for x2 (correlation .999): the equation with x2 instead is 6.5 times less likely, too little to decide. The data support "x2 or x3", not x3.

In both cases the second graph is the planted one, which a real report would not know; it would list the best graphs found within a fixed number of nats.

## Result: columns permuted one by one (156 fits, none failed; same 153 laws)

| measure | laws | real | permuted | change, median | 80% | 95% |
|---|---|---|---|---|---|---|
| all right | 153 | 0.654 | 0.797 | +0.146 | +0.103 to +0.194 | +0.081 to +0.222 |
| all right, wide tables | 46 | 0.478 | 0.739 | +0.268 | +0.176 to +0.369 | +0.135 to +0.424 |
| all right, other tables | 107 | 0.729 | 0.822 | +0.092 | +0.050 to +0.137 | +0.028 to +0.164 |
| share missed, terms detectable in both | 138 | 0.127 | 0.063 | -0.093 | -0.147 to -0.060 | -0.184 to -0.047 |
| wrong terms per law | 153 | 0.464 | 0.209 | -0.257 | -0.356 to -0.177 | -0.419 to -0.141 |

terms detectable in both: 462; missed with real columns 67, permuted 33
laws right in: both 97 real only 3 permuted only 25 neither 28

- **Mark met: correlation matters.** Right laws 65% -> 80% (median over tables +14.6 of 100, 80% +10.3 to +19.4). Of the 35 of 100 laws that are not right with real columns about 15 disappear, 20 stay, although more terms had to be found (556 against 475).
- Among the terms detectable in both versions 67 are missed with real columns, 33 with permuted ones; wrong terms per law fall from .46 to .21.
- The gain is larger on wide tables (48% -> 74%) than on the others (73% -> 82%).
- What stays (31 laws): 2 search; 29 evidence. No stand-in and no foreign input is left: every wrong term is another FORM of an input that belongs to the law, either in place of a missed term or beside the found ones. Curved terms stay hard: 17 of 50 missed (square, cube, ratio, log, sin, cos), linear ones 18 of 451.
- This run was on another host than the normal arm, both at 120 reference seconds (host factor 1.70 before, 1.83 after).

### Causes with permuted columns

154 laws, 31 not right: {'model': 28, 'tie': 1, 'search': 2} | score gap of the right ones: [0. 0. 0.]
search nats, quartiles [ 5.5  8.9 12.2 15.6 19. ]
model nats, quartiles [-21.7  -8.2  -3.6  -2.9  -0.6]

| kind | detectable | missed | missed in search laws | in model laws | median largest correlation of its inputs: missed | found |
|---|---|---|---|---|---|---|
| lin | 451 | 18 (4%) | 2 | 15 | 0.19 | 0.10 |
| inter | 47 | 4 (9%) | 0 | 4 | 0.10 | 0.11 |
| square | 15 | 4 (27%) | 0 | 4 | 0.07 | 0.05 |
| cube | 1 | 1 (100%) | 0 | 1 | 0.06 | nan |
| ratio | 6 | 3 (50%) | 1 | 2 | 0.07 | 0.05 |
| log | 10 | 4 (40%) | 0 | 4 | 0.07 | 0.11 |
| sin | 10 | 2 (20%) | 0 | 2 | 0.30 | 0.07 |
| cos | 8 | 3 (38%) | 0 | 2 | 0.50 | 0.04 |

| largest correlation of the term's inputs with another input | detectable | missed |
|---|---|---|
| 0 to 0.5 | 541 | 7% |
| 0.5 to 0.8 | 7 | 43% |

| missed terms | search | tie | model | median t |
|---|---|---|---|---|
| nothing, t < 10 | 1 | 0 | 9 | 5.1 |
| nothing, t >= 10 | 0 | 2 | 6 | 28.2 |
| same inputs, other form | 2 | 0 | 19 | 9.0 |

| wrong added terms | search | tie | model |
|---|---|---|---|
| extra form of a found input | 0 | 0 | 15 |
| for a missed term: same input | 1 | 0 | 16 |
