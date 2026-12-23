# Sparse linear regression with a few mild terms (working notes)
Data: auditor's open family, seeds 810,000-810,099 (audit/family.py). Ours = a331ec8.
- `gap_block.py`, `mild_drive.py`, `mild_shard.sh`: the runs. `loss.py`: truth against our answer. `decide.py`: reported equation, averaged prediction, equation closest to it.
- Old linreg sets, N = 50, one product: 6 real misses, truth 6-14 nats above our answer in all 6: search. The two other counted misses have the true form (factored); corrected by the auditor (grid-audit 0b18cd5): 53 of 60 right on linreg, not 51.
- Family, first 30 sets, the 7 with the largest excess error plus one with nothing detectable: the truth is below our answer in all 8, the detectable terms alone in 7 (level in 1): model, not search.
- Search variants tried: 4 (wide.py: gap / redraws 15 / 3, 40 / 3, 40 / 12, 1000 / 6). Solved 1 of 22 cases on the old misses; restarts agreed on a wrong state. Not adopted.
- Detectable terms against the empty equation, nats: a plain x costs ln p + 2.16 (grammar) + .69 (root count), less ln K! for the set. 810005: fit +67.3, coefficients -18.1, ln p -35.3, count -4.2, order +6.6, grammar -23.2 = -6.9.
- decide.py: the answer changed, not the posterior. Size rule fixed before the 100-set run: smallest projection with |avg - eq|^2 <= .1 V.
