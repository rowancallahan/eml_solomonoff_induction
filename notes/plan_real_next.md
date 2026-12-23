# Plan: more real data for development (nothing run, nothing downloaded)

Times are measured on this host: all of ours, Operon and PySR on one set, five folds = 15 fits = 10 min with 4 processes; ours alone about 3.5 min. "Host hours" = one such host. Order proposed: 2, 1, 3a, 3b.

**1. More real sets.** Rule first, committed, then the list, then your overlap check, then runs.
- Rule: that of real_sets_rule.md (real measurements, documented target, N >= 40, no time series of one object, same cleaning), with no fields or strata filled by hand: every eligible set enters. At most 3 sets per collection or uploader series, at most 2 per R package.
- Relatives out, by content and not by name only: same rows or same inputs as any listed set. The auditor has to compare with TEST, by column names and column hashes; I do not open TEST. The 15 removed sets stay out.
- All new sets are development. TEST stays as split.
- Expected yield: **60 to 80, not 100.** 66 sets of the earlier pool of 124 were eligible and not picked, but many belong to two collections (QSAR-TID, LimeSoda). PMLB overlaps OpenML heavily, and much of its rest is simulated (Friedman, Feynman, Strogatz). More than that means many near-copies from one collection, which are not independent sets.
- Sources: OpenML and PMLB answer from here; archive.ics.uci.edu is refused by this network, so UCI only through OpenML copies unless that host is allowed. Only this host reaches OpenML.
- Time: list and checks 1 to 2 hours; 70 sets x 10 min = 12 host hours for the three searches (4 for ours alone), about 1 for the linear packages and boosting. TabPFN: not estimated until the present run ends.

**2. Semi-synthetic sets.** Real inputs, planted law, real noise: truth known.
- Inputs: the measured development tables only (18 older + 19 new + 2 added = 39; the 10 simulated ones cannot stand for real inputs or real noise). Law: drawn by the auditor's family (linear terms + 0 to 3 mild terms), the same size rule for a "detectable" term, inputs drawn among the real columns.
- Noise: held-out residuals of boosting on ANOTHER development set (donor), each fold scaled to sd 1. Uneven variance is kept: the row whose law value has rank q gets a residual drawn from donor rows whose prediction has rank near q. Donors with fewer than 20 distinct y are left out (rounding, not noise).
- **Three arms on the same table and law**: normal noise; donor residuals shuffled (shape only); donor residuals by rank (shape and uneven variance); same variance in all. The differences answer the owner's question directly: what does the noise shape cost us in right terms and in error?
- Weak points: boosting's residuals contain its own lack of fit, so tails and unevenness are probably overstated. Real inputs are correlated, so a neighbour of the right input can be as good; grade "right" and "right up to an input with correlation > .95" separately. 39 tables are the unit, not the draws.
- Seeds: one development block, one block sealed by the auditor.
- Time: 49 tables x 2 laws x 3 arms = 294 fits per method, no folds: 3.5 host hours for ours, 10 with Operon and PySR. The 28 older tables load on every host, so this can be shared.

**3. RNA-seq.** recount3 on amazonaws.com answers (one header request, 200). Its own index server is refused.
- Step 0, metadata only: count the studies with N >= 40 and a usable target. Until then every number below is from memory.
- **Independent studies are few.** GTEx is ONE study: about 950 donors, the same donors in many tissues, and public age only in 10-year brackets, so a poor target. TCGA: exact age, about 30 cancer types with different patients but one laboratory pipeline: call it 1 programme with 30 cohorts. SRA: thousands of studies, but age is free text; I would expect some tens usable. Unit of every interval = study (TCGA: cohort, reported apart), never gene or column sample.
- (a) y = age (or a documented tissue score), normal noise. Inputs: log2(count x 1e6 / total + 1) of genes drawn at random among those with a median count >= 10, plus log total count. p = 200, one draw per study, fixed by hash; p = 1,000 as a second look. Expect a DENSE signal: this tests "more evidence", not the equation.
- (b) y = count of one gene, inputs = the others as in (a), offset = log total count. Noise: negative binomial with free dispersion. a331ec8 has only normal, lognormal and Poisson, and I found **no negative binomial patch with an offset on the branches I may read** (only the old code behind notes/glm.md). Please name the commit; otherwise this part starts with writing and checking that patch.
- 10 target genes per study are repeats inside that study: averaged before any interval.
- Leaks: technical batches, sex and tissue mixtures; one tissue per set.
- Time: step 0 one hour. (a) 40 sets x 10 min = 7 host hours. (b) not estimated before the patch exists: counts were over budget in earlier runs (33 of 47 nb2 draws, notes/rand_bench.md on mild-symbolic).

**4. Noise shape on the real sets: done from stored fits** (`real_noise.py`, results/real_noise.json; 36 sets, the 11 new ones follow).

| | sets of 36 |
|---|---|
| excess kurtosis > 1, residuals of our equation (its own scale) | 17 |
| the same, boosting | 20 |
| spread between upper and lower third of the predictions differs by more than 1.5 times, boosting | 13 |
| the same after our choice of normal or lognormal noise | 3 |
| held-out gain > .05 nats per row from Student t instead of normal | 6 |
| the same from uneven variance | 3 |
| the same from both together | 10 |

**Correction: 10 of these 36 are simulated.** On the 26 measured sets: kurtosis > 1 on 15 (boosting 17), uneven spread on 12 with boosting and 3 after our noise choice, gain > .05 from t on 5, uneven variance 3, both 8; median kurtosis 1.33 against .30 on the simulated ones. The reading below is unchanged.

Largest gains: forest_fires 1.59 nats per row, house_16H .53, yacht .48, cellulose .13, riboflavin .13, energy .10. Median over sets: .017.
- **Reading: tails matter more than uneven variance.** Choosing between normal and lognormal already removes most of the unevenness.
- A robust refit gains nothing in squared error because it changes the constants little. The price is elsewhere: .05 nats per row is 50 nats at N = 1,000, against about 5 to 10 for a term. With a normal noise model on such sets the evidence for terms is wrong by enough to add or drop terms. Whether that happens is not shown here; plan 2 shows it.
- So: no change of the noise model now. If plan 2 finds a loss in right terms, the candidate is one prior on the tail (t with free degrees of freedom), argued as a prior.
