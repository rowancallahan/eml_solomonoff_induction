# Side group of the family test: BMS and SISSO++ on all sets with at most 50 inputs
Conditions: grid-audit notes/family_plan.md, addition of 25 December (after the draw, before any fit). Nobody here has opened data_family_test.
Files: `family_side.py` (8e5e5b5c8d36ce95), `family_side.sh` (cc3a6ff007e383e0), `family_side_check.py` (trial check only). The driver imports new_law_drive.py (ad0d5b1f945c16ab) and new_law_env of synthesis 8fb433ad unchanged: package versions, start, memory watch, host factor and the settings for up to 4 inputs are those of test no. 1.

## What differs from test no. 1, all accepted by the auditor before the trial
| | | kind |
|---|---|---|
| BMS | text read without pow2 / pow3 (the lost sign); inputs positive only if all data are; fac(z) = gamma(z + 1); raw text and constants in every row | repair of our adapter |
| BMS, 5 to 50 inputs | prior file: smallest number of inputs >= p, 39 above that; largest number of constants <= 10 (the written rule of rand_base.py) | setting that was open |
| SISSO++ | asks for at most a third of the existing features at every number of inputs, at the smaller setting too (coded before only for 1 and 2 inputs, and with a wrong storage level there) | repair |
| SISSO++ | a setting's main fit gets a sixth of the time left, then the next lower one, order 2, 1, 0 | departure, in the package's favour |

- **Completed by me, please look:** for 17 and for 18 to 39 inputs BMS has no prior file with at most 10 constants, and the written line would have crashed. Taken: the file with the fewest (17: 14 constants, 18 and more: 39) and 10 constants in the fit, as the grid did with the 39 file on its linear sets.
- SISSO++'s picks: `sissopp` = size by cross-validation within one standard error, as in test no. 1; `sissopp_bic` = lowest BIC of the three sizes, the second pick of the grid. BMS has one equation.
- Everything counts in the 120 reference seconds. Memory: 8 GB resident per fit; SISSO++'s worker also 8 GB address space, as before.

## Trial, status only (dev_00: 6 sets; breadth debug sets, grid-audit c2c0cb3: 34 sets, 5 to 49 inputs)
| | fits | failed | late | longest | memory | setting used |
|---|---|---|---|---|---|---|
| BMS | 40 | 0 | 0 | 120.2 s | .26 GB | |
| SISSO++ | 40 | 0 | 0 | 84.2 s | .22 GB | full 24, smaller 16, smallest 0 |

Every printed equation, all picks included, gives the package's own training error (1%), and the grading script reads the rows of dev_00 (its output was not looked at). Drift 5% and 12%. **Both can run fairly at these sizes.**

SISSO++ with the order of test no. 1, for the record: of the 34 breadth sets 7 would have failed (5 stopped at 200 s, 2 late), all with 28 or more inputs; setting used in the other 27: full 22, smaller 5. That pass drifted by 23%. On dev_00 only the 3 sets with 9 to 14 inputs were run, all in time; with 30, 31 and 38 inputs the full main fit alone took 120 s or more in the first timing.

Rehearsal of family_side.sh from a fresh clone with the environment of test no. 1 already there, on dev_00: set-up, 12 of 12 fits, drift 13%, rows committed and pushed to a local folder. An earlier try on the breadth sets was stopped: the host was very slow (factor 7). Not rehearsed: a set-up from nothing (it is setup.sh of test no. 1, unchanged) and a repeat after drift.

## Run
178 sets expected (test1 129, breadth 26, dense 23; the auditor's count): 356 fits in 28 files, one file = one shard. About 38 s x host factor per set (4 fits at once): test1 4.5 min per file, breadth and dense 3.5 min, times the host factor, plus 1.5 min for the host factor itself. In all about 2 host hours at factor 1, 3.5 at 1.8, without repeats.
Per host, in a checkout of its own branch at the frozen commit, not beside the main run (branch search-additive: only the host named search-additive, which commits rows under results/family_side_* only):
`bash family_side.sh HOST TAG_qq [TAG_qq ..]`     TAG_qq: test1_00 .. test1_17, breadth_00 .. 04, dense_00 .. 04
Rows: results/family_side_TAG_qq.jsonl. "PUSHED" = complete, "MOVED" = drifted twice, needs another host. For the grading: `python family_side.py arms OUT ROWS..`
