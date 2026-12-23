# Rule for many more real development sets (written and committed before any set was listed)

1. **Eligible**: rules 1, 2, 3 and 5 of real_sets_rule.md and its cleaning, unchanged: real measurements, documented numeric target with at least 10 distinct values, N >= 40, 2 <= p <= 20,000, not one time series of a single object, download <= 200 MB, licence or terms named.
2. **Sources**: OpenML (all active sets that have a regression task or a numeric default target) and PMLB regression sets. UCI sets come through OpenML copies.
3. **No quotas by field or size.** Every eligible set enters, except: at most 3 per collection (series of sets with a common name stem, uploader and kind, such as QSAR-TID, LimeSoda, delays or prices by year), chosen by sha256 of "source:name", smallest first.
4. **Relatives out**: any set with the same rows, the same inputs or the same underlying study as (a) one of the 28 older sets, (b) any name on data/real_sets/list.json (both halves) or extra.json, (c) one of the 15 removed sets, (d) an earlier entry of this list. Judged here by name, description, column names, N and p. TEST data are not opened for this: the comparison by column content with TEST is the auditor's.
5. Among versions of one set: the one with the original values and most rows; a tie by the lower OpenML id.
6. **Judging "real" and "documented target"** is by hand from the description. Every set that is looked at and left out is listed with a reason in one word: simulated, relative, series, target, small, text, licence.
7. All sets are **development**. The list shows source, id, N, p, target and collection, nothing about y. No file is downloaded and nothing is fitted before the overlap check has come back.
8. A set that fails the cleaning after download leaves the list; it is not replaced.
