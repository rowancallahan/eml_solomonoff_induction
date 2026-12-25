# Where the time goes: a331ec8 against main-next, stage by stage

`stage_trace.py`, rows in results/stage_trace.jsonl. 8 open development laws (850,001-850,011), 1,800 rows, 200 s, seed 0, one fit at a time. Diagnosis only; nothing in the package changed.
Arms: **old** = a331ec8; **new** = main-next (w = 1/2); **noscan** = the combined candidate without the sine scan (old share w).

## Correction
"main-next scores half as many equations" was a misreading of `n_scored`. It counts only structures scored by the chains, plus up to 50 adopted ones. The exact fits of the peel, which take most of the time, are not in it. It mainly says **whether the second chains were reached**: without them it is below 200, with them several hundred.

On the 45 raw VaSST sets, fits above 250 (there is no value between 194 and 299):

| | old | new, w = 1/2 | new, old w |
|---|---|---|---|
| FCE | 3 of 15 | 0 | 0 |
| CPE | 9 of 15 | 3 | 2 |
| CL | 14 of 15 | 8 | 11 |
| all | **26 of 45** | **11** | **13** |

So on those sets the new version more often spends all its time in the peel. The old share w does not repair it.

## On the development laws the loss does not appear
All three arms reach the second chains on the same 4 of 8 laws.

| mean per fit | old | new | noscan |
|---|---|---|---|
| pilots, s | 14.6 | 11.8 | 12.1 |
| scan, s | - | 14.4 | - |
| climb of start 1, s | 56.0 | 67.0 | 52.5 |
| climb of start 2, s | 12.6 | 26.7 | 10.8 |
| climb of start 3, s | 41.1 | 13.3 | 41.0 |
| climbs of starts 4 and 5, s | 17.1 | 11.0 | 13.8 |
| adopting, s | 7.5 | 0.4 | 10.4 |
| second chains, s | 49.2 | 49.5 | 59.4 |
| first chains, finiteness, final step, s | 1.5 | 1.2 | 1.0 |
| `n_scored` | 478 | 448 | 558 |
| exact fits in the peel (of them in the scan) | 1335 | 1356 (232) | 1352 |

`clean` takes about 0.6 s and is inside the climbs.

## What it says for a share of the time per start
1. **The limit is spent in the climbs of one to three starts.** On 4 of 8 laws the second chains are never reached, in any arm. Extremes: 850,005 start 1 takes 188-198 s in all arms; new on 850,008 start 1 takes 166 s; new on 850,007 start 2 takes 187 s. The later starts then get about 1 s each.
2. **The scan itself is cheap**: 14 s on average, 6-12 s typically, but 56 s on 850,004. It needs a limit of its own.
3. **The scan's start costs more to improve.** On the four laws that end in the peel, climb seconds per exact fit, old to new: .094 to .169, .097 to .115, .076 to .147, and .362 to .191 (850,005, the other way). Longer equations with more constants would explain it; I have not measured that.
4. **Adopting has no time check**: 59 s on 850,005 (old and noscan), so those fits end at 266 and 268 s instead of 200. A share per start does not cover this.
5. The scan is also worth its time: on 850,007 log posterior -1208 (old, noscan) against 3041 (new).

## Limits
8 laws, one seed, one run each. The laws do not reproduce the VaSST loss, so this does not prove its cause; it fits search-additive's finding (the scan's start replaces the chains' start, goes first and uses up the time). New and noscan also differ in w. Seconds per stage depend on the host: 1.31 before and 1.39 after.
