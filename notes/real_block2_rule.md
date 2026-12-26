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

# What the rules gave (26 December; the rules above are unchanged)
**50 sets, 25 of them with more than 50 inputs, sealed.** No method ran on any; of y only type, row count and number of distinct values were seen.

| | rows under 100 | 100-499 | 500-1,499 | 1,500 (cap) |
|---|---|---|---|---|
| p > 50, 25 sets | 6 | 11 | 5 | 3 |
| p <= 50, 25 sets | 8 | 6 | 4 | 7 |

- Wide sets: p 51-200 in 7, 201-999 in 11, 1,000 or more in 7; p > n in 14. Strongly correlated inputs (median over inputs of the largest |r| above .9): 14 wide, 2 narrow.
- Fields: economics 8, chemistry 7, environment 7, social science 7, medicine 6, agriculture 6, engineering 4, genetics 3, food 2.
- Gone through: OpenML's catalogue (7,523 entries) and the data of all R packages of conda-forge and bioconda that hold data (2,480 loaded without extra classes; objects needing other packages were not opened), and one collection of R data on PyPI. 87 candidates in the pool, 79 eligible, 25 eligible wide ones, all taken; as many narrow ones by hash order. So the number of wide sets is the limit, not the narrow ones.
- **Overlap:** every numeric column of the candidates compared with 179 used tables: two candidates turned out to be used sets under another name and are out. Four used tables could not be compared by value, only by name and size.
- **Expected width with 50 sets:** 95% interval about +-.050 against lasso, +-.077 against Operon, +-.046 against PySR. **A true difference of .05 would be decided in about 47%, 27% and 45% of cases:** better than 19 sets, not enough for a sure verdict on .05. A difference of .10 is a realistic aim.
- Weak points: entry into the pool is the auditor's judgement, made after the auditor had seen where our method loses; three soil sets and three activity sets are sister sets of used ones (same collection, other samples or molecules); the sets are public.
- **Sealed:** `data/real_block2.enc` (sha256 f779365d0f7acc5d, AES-256, pbkdf2 200,000 rounds) holds names, sources, targets, hashes of the cleaned X and y, the reasons for every candidate left out, and the programs. sha256 of the list 46e7f5377a542b0f501ce96ad62108edd2a80f72e14489831730fffb6c0958d6, of the archive adb55214b39c318315c128a25f91aecab1361ff5b6f44f76bbb7d4bee5d2aaf7. The key goes to the owner; the auditor has a copy in a machine that will not last.
- Limit of the secrecy: the auditor's own session log shows names. Nobody who works on the method should read it.
- **Use:** once, for one frozen version, with the owner's yes, entered in the running count first.
