# Run on the real sets, TEST half (21 sets, once)
Plan, arms, grading and what counts as a failure: grid-audit `notes/real_test_plan.md`. Version: final-v3-fix 9db21775. Programs: the commit in the head of `notes/real_shards.tsv`; none may change before the grading.

**Jobs, 95:** per set `sym` 0/2 and 1/2 (ours, Operon 30, PySR 30 and 120), `lin` (14 linear arms, library with 1/x), `tab` (TabPFN, a reference); `side` (BMS, SISSO++) for the 11 sets with at most 50 inputs.

**One host** (branch name = host name; checkout of the repository):
`git fetch -q origin synthesis && git show COMMIT:real_host.sh > /tmp/real_host.sh && bash /tmp/real_host.sh real-N`
as one tracked background task. COMMIT = the commit of the programs, c70c689b (real_host.sh fa53ab1698c4b54f).
1. Real-1 starts alone. The others start when its log (`/tmp/real1/work.log`) shows `SETUP OK` and `START`.
2. The 2-hour limit of a tracked command stops the work too: give the same command again. Finished fits are kept; a fit that was cut off runs again in full.
3. Nothing else runs on the machine. Nobody opens a row, a prediction or an `_own` file before the auditor's grading is out.
4. An error that stops the work twice at the same place: report the last 30 lines of the log, change nothing.

**Moving a job** (as in the family test): only if its host has not started it, has drifted twice on it, or has gone (no push and no answer for an hour, or stopped by the owner's order). It goes to the spare real-6 or to a host that has finished its own jobs. The move is written into the list, one commit with the reason, before the new host starts. Only rows of the host named in the list count. A crash, a timeout or too much memory is a result of that method and never repeated.

**End:** all 95 jobs in, `real_collect.py collect`, commit with sha256.json to the auditor, line END in the list.

## Course of the run
- Start: real-1 09:53 UTC, real-2 to real-5 10:02 UTC (26 December).
- Move 1, 11:40 UTC: lin real_13 0/1 from real-4 to real-1. It drifted twice on real-4 (10:26 and 10:33; both .drift files are on its branch). Real-1 is the first host to have finished its own 13 jobs.
- Moves 2 to 5, 12:22 UTC, only to save time: sym real_17 0/2 and lin real_16 0/1 from real-3 to real-2, lin real_03 0/1 from real-3 to real-5, lin real_17 0/1 from real-4 to real-1. Their hosts had not started them (real-3 was at sym real_09 0/2, real-4 at sym real_18 0/2, each with one more job before these); real-1, real-2 and real-5 had finished all their own jobs.
- Runs repeated because the speed of the host changed by more than 20 %: 9, all .drift files are on the host's branch. real-1: sym real_06 1/2, lin real_13 (after move 1; its repeat counts); real-2: lin real_15; real-3: sym real_01 0/2; real-4: lin real_06, lin real_13 twice (move 1), sym real_12 1/2, sym real_14 0/2; real-5: none.
- Stops: only the 2-hour limit of the tracked command, about 12:00 UTC; each host was started again with the same command. Starts from the logs ("WORK STARTS", UTC): real-1 09:53 and 11:53; real-2 to real-5 10:02 and 12:02. One stop per host, at about the time of its restart (inferred, the logs hold no stop time). All five ended with ALL JOBS DONE.
- End: last job 12:41 UTC. `real_collect.py collect results/real_test`: 95 of 95 jobs, 21 sets, 137 files, 2,105 rows, all block hashes equal to the export, no moved job on its old host except the two drifted runs of move 1.
- Fits not ok (status only, nothing opened): lasso with the library 25 of 105 out of time (each of its 3 variants); susieR with the library 4 out of time and 3 crashes (each of its 2 variants), cause open until the grading. All other arms: every fit ok by status; late fits are judged by the grader.
- Graded 12:51 UTC (grid-audit 5fac2f05, `notes/real_test_result.md`): ahead of no package; behind lasso, spike-and-slab and (just) susieR on the plain inputs, and behind TabPFN; Operon, PySR, BMS, SISSO++ and ridge open. The 3 susieR crashes are a fault of OUR term library (columns up to 1e155), on a set not counted as measured. The freeze ends; the 21 sets are development data, and there is no second TEST.
