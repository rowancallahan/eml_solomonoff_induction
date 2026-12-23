# Which public regression sets widen the real-data suite

Written and committed before any candidate was listed and before any method ran on one.

**Sources** (official only): OpenML, UCI, scikit-learn, PMLB, and R / Bioconductor packages as built by conda-forge or bioconda (pinned by build and sha256; .rda and lazy-load files are read only in R, in an empty directory, and exported to CSV). No pickles.

**A set is eligible if**
1. it holds measurements of real things: no simulated data, no formula-generated targets, no synthetic enlargements of a smaller set (e.g. OpenML "BNG");
2. its target is numeric with at least 10 distinct values and is the target its source documents (several documented targets: the first);
3. 40 <= N, 2 <= p <= 20,000 after the cleaning below; rows are not an ordered time series of one object;
4. it is not one of the 28 development sets, nor another version of one, nor another version of a set already on the list (same rows, or the same X with another target);
5. source, version and licence or terms can be named, and the download is <= 200 MB.

**Cleaning, the same for all**: drop identifiers, dates, free text, and columns that are other targets or are computed from the target; drop columns with more than 20% missing, then rows with any missing; nominal columns become 0/1 indicators without the first level (more than 20 levels: dropped); constant columns dropped. N > 1500: 1500 random rows, seed 0. No other transformation, no removal of outliers, y as published.

**Strata** (after cleaning, N before the 1500 cap): wide, p >= N/5: 25 sets; middle, p < N/5 and p >= 10: 15; small, p < 10: 15.
Fields: genomics, chemistry, spectroscopy, medicine, agriculture and ecology, materials and engineering, economics and social science, environment and earth, other. At most 5 per field and stratum, at most 4 per R package, at most 3 per OpenML uploader collection.
If more are eligible than a stratum takes, the order is sha256 of "source:name", smallest first, skipping a set when its field, package or collection is full. If fewer are eligible, all are taken and the shortfall is reported, not filled from elsewhere.

**After the coordinator's removals** the rest is split at random, by stratum, half development and half TEST (seed: first 8 hex digits of the sha256 of the sorted final name list). TEST is not run, plotted or summarised until a version is frozen. The list shows N, p and the source only: no correlation, fit or other summary of y beyond its number of distinct values.

## What the rule gave (added after it was applied; nothing above was changed)

`real_sets.py` holds the pool: 124 sets I judged eligible from the 1,837 OpenML regression sets with N >= 40 and p >= 2, and from the data of 33 R / Bioconductor packages. Entry into the pool is a manual judgement (real or simulated, documented target); the pick from it is mechanical. QSAR-TID (868 sets) and LimeSoda (18 wide ones) entered by the same hash order. UCI sets come through their OpenML copies; UCI's own list was not searched separately.
Pick: 55 sets, wide 25, middle 15, small 15, no shortfall. `data/real_sets/list.json` has URL, version, licence and sha256 of each. Not eligible after cleaning: listeria (rows left), treepipit, gala.
Three pairs were treated as versions of one set: autoHorse / autoPrice, colleges_usnews / College, cocomo / nasa.
N and p were known to me when the pool was made; no method was run and y was not looked at beyond counting its distinct values.

## After the overlap check

The coordinator removed 15 sets, some at random, without saying why; 40 remain (17 wide, 13 middle, 10 small), `data/real_sets/list.json`. No refills. Files of removed sets and of pool members never picked are deleted and not used.
Change to the rule: the split into development and TEST is drawn by the auditor, not by the seed named above. Only the development half may be run.

Split drawn by the auditor (branch grid-audit, 0b18cd5; `data/real_split.json` and `audit/real_folds.py` are its files, unchanged): 19 development, 21 TEST. `real_sets.py` refuses a TEST set unless FROZEN is set, and their local files are deleted. TEST contents seen here before that: N, p, column names and the number of distinct y values, nothing else.
Row order and cleaned values of the 19 are fixed by `data/real_sets/clean_hashes.json`, checked at every load.

## Addition for the empty cell "wide and sparse" (written before any set was listed or looked at for it)

After tagging, only one wide development set is sparse. Extra candidates, up to 10:
1. all rules above hold (eligibility, cleaning, caps per field and package), and p >= N/5;
2. field: genetics or chemistry **with documented few strong inputs**: a publication or the package's documentation, independent of our fits, says that a few named inputs (loci, genes, groups, wavelengths) carry a large part of this target. The sentence and its source are recorded per set;
3. sources as above; not from LimeSoda, not QSAR-TID, none of the 15 removed sets, no other version of a set on any list;
4. order when more than 10 qualify: sha256 of "source:name", smallest first.
The tag (sparse, dense, unclear) is still computed from the data, after the overlap check, and is reported whatever it is. A set stays even if it turns out dense. This cell is chosen for sparsity, so it answers "how do we do where few inputs matter", not "how common is that".

### What the addition gave: 5 names, not 10

Sources checked: the R packages available on conda-forge / bioconda (qtl, qtl2, NAM, spls, chemometrics, caret, mixOmics, BGLR, ropls, pls) and the earlier pool. Sizes are as published, before cleaning. Nothing fitted, y not looked at beyond the number of distinct values (tpod: 138). References found through PubMed.

| source: name | target (first documented) | N x p | documented strong inputs |
|---|---|---|---|
| qtl 1.60: multitrait | X3.Hydroxypropyl (a glucosinolate, Arabidopsis lines) | 162 x 117 | AOP3, at one place on chromosome IV, makes hydroxyalkyl glucosinolates ([10.1105/tpc.13.3.681](https://doi.org/10.1105/tpc.13.3.681)); one locus controls nearly three quarters of the variation in total aliphatic glucosinolates among ecotypes ([10.1104/pp.126.2.811](https://doi.org/10.1104/pp.126.2.811)) |
| qtl 1.60: bristle3 | SBmale (sternopleural bristles, Drosophila) | 66 x 29 | two factors on this chromosome ([10.1093/genetics/139.3.1273](https://doi.org/10.1093/genetics/139.3.1273)) |
| qtl2 0.46: iron | liver iron, mouse F2 | 284 x 66 | loci on chromosomes 2 and 16 ([10.1002/hep.21233](https://doi.org/10.1002/hep.21233)) |
| NAM 1.8.0: tpod | share of four-seed pods, soybean | 196 x 376 | the gene Ln regulates seeds per pod ([10.1105/tpc.112.104968](https://doi.org/10.1105/tpc.112.104968), [10.1270/jsbbs.16201](https://doi.org/10.1270/jsbbs.16201)); shown in other crosses, not in this one |
| caret 7.0-1: BloodBrain | logBBB | 208 x 134 | two inputs, polar surface area and logP, on another set of 55 compounds ([10.1021/js980402t](https://doi.org/10.1021/js980402t)); in this set's own paper trees reach a Q2 of only about .5 ([10.1007/s10822-005-9001-7](https://doi.org/10.1007/s10822-005-9001-7)) |

Weak points: iron and multitrait have missing genotypes, so the cleaning may drop rows or markers, and iron is close to the limit p >= N/5; bristle3 is small; neighbouring markers are strongly correlated, so "the right input" is a region, not one column.
Left out: bristleX (17 markers for 92 lines: not wide), PAC, liver.toxicity, mice (spls), mice_bmi, grav2: no documented few strong inputs found for the target; spls yeast: p < N/5; listeria: failed cleaning before; the fake.* and mapthis sets: simulated. The HIV drug-resistance data would fit the cell well, but their source is not among those the rule allows.
multitrait and BloodBrain were in the first pool and not picked; their files had been deleted and would be downloaded again.

### After the overlap check

Allowed, all for development: bristle3, iron, tpod. The auditor's split is unchanged. Folds: the auditor's rule (`real_folds.py`) with the new names. Inputs: genotypes only.
After cleaning: bristle3 65 x 29, tpod 196 x 376, iron 282 x 30. Iron: 36 of its 66 markers have more than 20% missing, so p < N/5: by the rule above it is not wide and does not enter this cell. It is not run. So the cell gains two candidates, not three; whether they are sparse is for the tag to say.
