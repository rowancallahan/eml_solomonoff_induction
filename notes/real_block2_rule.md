# A second sealed block of real sets: rules
Asked for by the coordinating session on 26 December, after the TEST half was used (`notes/real_test_result.md`). **Written before any candidate was listed or opened.** Seen so far: that OpenML's catalogue (names, sizes) downloads, its first entry, and which hosts answer. The auditor collects and keeps the block; nobody else sees a name before its test. No method runs on it before that. Its use needs the owner's yes, once.

## Size
From the spread of the differences in the TEST half (`audit/real_power.py`; half the sets with over 50 inputs; true difference .05):

| sets | 95% interval against lasso / Operon / PySR | chance that it excludes 0: lasso / Operon / PySR |
|---|---|---|
| 40 | +-.052 / .086 / .050 | 42% / 37% / 32% |
| 80 | +-.038 / .062 / .037 | 55% / 38% / 52% |
| 120 | +-.033 / .049 / .029 | 80% / 43% / 85% |

So **40 sets do not decide a difference of .05**. Goal: as many eligible sets as there are, at most 120. (19 sets give the spread only roughly; 60 draws per cell, so +-13 points on each chance.)

## Eligible
1. **Measured** on real objects or surveyed, and a source says so in words (description, package documentation, paper). Simulated, computed (also computed chemistry), enlarged, or of unknown origin: out, before the block is closed, not afterwards.
2. Target: numeric, at least 10 distinct values, named as the target or response by the source; several: the first named; none named: out. Counts, ratings and prices are allowed.
3. After the cleaning of `real_sets.py` (unchanged; same 1,500-row cap): N >= 40, 2 <= p <= 20,000; no ordered series of one object; download <= 200 MB.
4. **Not used before:** none of the sets on any list of this project (28 older, 40 with the 15 removed, pool, 70 more, extra; development and TEST), no other version, no other target of such a table. Checked by name, by size, by column names and by value: a column of inputs with the same sorted values as one in a used set, where the file is at hand, is looked at and decided before the block is closed.
5. One table gives one set. At most 3 sets of one collection or study series, at most 4 of one package, at most a sixth of the block from one field. Targets of the QSAR-TID collection share their 1,024 columns: at most 3.

## Sources
OpenML, and data in R and Python packages as built by conda-forge, bioconda or PyPI (version and sha256 kept). UCI, CRAN, Bioconductor, GEO, Zenodo and Dryad are not reachable from here; their sets come in only as copies in the sources above.

## Choice
- Entry into the pool is a judgement, from name, description, column names, N and p only. For every candidate the reason in or out is written into the sealed list.
- Of y only this is computed: type, number of rows, number of distinct values, missing values. No correlation with y, no plot, no summary, no fit.
- More eligible sets than places: order by sha256 of "source:name", smallest first, skipping what is full by rule 5. **At least half with p > 50**; if the wide sets are fewer, narrow ones are drawn down to their number only as far as 40 sets in all remain, and the shortfall is reported.
- Correlation AMONG the inputs is computed (median over inputs of the largest |r| with another input) and reported as counts, not used for the choice.

## Sealing
Names, sources, targets, hashes and reasons go into one file; it is pushed encrypted to `grid-audit` with the sha256 of the plain text; the key goes to the owner. The coordinating session gets numbers only. Afterwards no set is added, removed or exchanged.
