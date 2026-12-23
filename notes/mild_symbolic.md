# Sparse linear regression with a few mild terms (working notes)
Data: auditor's open family, seeds 810,000-810,099 (audit/family.py). Ours = a331ec8.
- `gap_block.py`, `mild_drive.py`, `mild_shard.sh`: the runs. `loss.py`: truth against our answer. `decide.py`: reported equation, averaged prediction, equation closest to it.
- Old linreg sets, N = 50, one product: 6 real misses, truth 6-14 nats above our answer in all 6: search. The two other counted misses have the true form (factored).
- Family, first 30 sets, the 7 with the largest excess error plus one with nothing detectable: the truth is below our answer in all 8, the detectable terms alone in 7 (level in 1): model, not search.
- Search variants tried: 4 (wide.py: gap / redraws 15 / 3, 40 / 3, 40 / 12, 1000 / 6). Solved 1 of 22 cases on the old misses; restarts agreed on a wrong state. Not adopted.
