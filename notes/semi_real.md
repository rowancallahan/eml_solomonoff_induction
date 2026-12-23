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
**Split of the work**: runner-1 fits 37 tables (592 fits). uci_auto_mpg and uci_yacht (8 laws, 32 fits) are fitted on this host: both files were downloaded here from archive.ics.uci.edu on 23 December, 03:51 UTC, when this network still allowed it, and match the hashes in data/papers/manifest.json; the site is refused on both hosts now. No files were copied between hosts.
