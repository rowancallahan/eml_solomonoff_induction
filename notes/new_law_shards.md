# New-law test: who runs which shard (72 shards of 5 laws)
Fixed before the data existed; by measured host speed. Command per host: `new_law_env/shards.sh` (see its header). A shard that drifts twice moves; moves are added below.

| host | shards |
|---|---|
| srbench | 0 11 22 33 44 54 64 |
| noise | 1 12 23 34 45 55 65 |
| trig-pysr-b | 2 13 24 35 46 56 66 |
| grid-linear | 3 14 25 36 47 57 67 |
| trig-operon | 4 15 26 37 48 58 68 |
| pysr-b | 5 16 27 38 49 59 69 |
| bms-a | 6 17 28 39 50 60 70 |
| search-additive | 7 18 29 40 51 61 71 |
| v2-wide | 8 19 30 41 52 62 |
| synthesis | 9 20 31 42 53 63 |
| grid-mae | 10 21 32 43 |

## Log of the run (status, time and host factor only)
Data commit 05805e8, driver 37ad88a; hosts started 23:45-23:48 UTC, 22 December.
- First tries over 20%, repeated in full on the same host, .drift files kept: shard 4 (trig-operon, -30%), 7 (search-additive, -27%), 19 (v2-wide, -33%).
- **Moved:** shard 0 drifted twice on srbench (-33%, -20.4%), goes to noise.
- v2-wide's container restarted during the second run of shard 19 (before 00:40 UTC). The 9 rows finished before the restart: 850019 ours, operon, bms, pysr, sissopp; 850091 ours, sissopp, operon, pysr. The other 16 ran after it at the same factor (1.302); factor after 1.278, so the shard counts (rule confirmed by the auditor before the factor was known).
- trig-pysr-b's container restarted about 00:55 UTC, after shard 46 was measured and before any of its jobs had finished; started afresh.
- srbench: first try of shard 11 drifted (+22%), the second counts (+15%). synthesis: first try of shard 31 drifted (+25%), repeated.
- **Reassigned at 01:14 UTC, not started anywhere, only to finish earlier** (no result known): 61 search-additive -> v2-wide, 71 search-additive -> pysr-b, 64 srbench -> bms-a, 63 synthesis -> trig-pysr-b. The old host skips them through an empty placeholder file that is never committed.
- **Moved:** shard 45 drifted twice on noise (+42%, -34%), goes to v2-wide. First tries over 20%, repeated: 18 (search-additive, +26%), 32 (grid-mae, just over 20%).
- Shard 51 (search-additive, not started) is reassigned too. Shard 0: host open, noise has become unsteady.
- trig-operon's machine restarted about 01:18 UTC during shard 48: 3 rows were finished before, the other 22 run after it at the stored factor (1.21). Rows are stored in the order they finish, so the first 3 rows of the file are the ones before the restart.
- noise's container restarted about 01:21 UTC during shard 55: the first 4 rows of the file ran before, the other 21 after it at the stored factor (1.096).
- **Moved:** shard 36 drifted twice on grid-linear (-24%, +31%), goes to pysr-b. Shard 0 goes to bms-a (noise never started it).
- search-additive's machine restarted about 01:31 UTC during shard 29: the first 16 rows ran before, the other 9 after it at the stored factor (2.136).
- Confirmed not started by search-additive: 51 goes to trig-pysr-b, 61 to v2-wide, 71 to the first free host.
- Limit of the method for every shard with a restart: the driver keeps the factor from before it, so the time budgets of the later rows follow the old speed; only a difference over 20% at the end leads to a repeat.
- 71 goes to grid-mae (first free host, 01:44 UTC).
- pysr-b's container restarted about 01:43 UTC during shard 59: the first 21 rows ran before, the last 4 after it at the stored factor (1.966).
- First tries over 20%, repeated in full: 55 (noise, +44%, restart in the middle), 29 (search-additive, -47%, restart in the middle; the second try counts), 59 (pysr-b, -23%, restart in the middle).
- srbench's container restarted about 01:57 UTC during shard 33; its stored rows are kept, the rest runs at the stored factor (2.062).
- 02:01 UTC, asked for, valid only once the old host confirms: 36 pysr-b -> bms-a, 54 and 64 srbench -> free hosts, 68 trig-operon -> free host.
- **Rule for 54, 64 (srbench) and 58, 68 (trig-operon), written 02:11 UTC before any host has started them:** the run of the NEW host is the one that counts: 54 and 64 search-additive, 58 bms-a, 68 synthesis. The old hosts' sessions have not read the request to skip them; if their scripts still reach one of these shards, that run is void whatever it contains, and its file is listed here.
- Correction for shard 29: the mixed run (16 rows before the restart, 9 after) is the DRIFTED try. It was repeated in full after the restart (1.084 -> 1.174); all 25 rows that count are from that run.
- Shard 33 (srbench): all 25 rows ran before the restart, only the closing calibration after it (2.062 -> 2.447, +18.7%, counts).
- trig-operon shard 48: the mixed run drifted (1.21 -> 2.767), repeated in full. grid-mae shard 71: first try drifted (-24%), repeated. 36 runs on noise (not bms-a).
- **Moved:** shard 48 drifted twice on trig-operon (1.21 -> 2.767 across the restart, 2.784 -> 2.163), goes to noise. trig-operon's script then went on to 58 about 02:11 UTC, about when the rule above was committed; that run is void by the rule (asked to stop).
- Shard 63: first try on trig-pysr-b drifted (1.501 -> 2.355, +57%), repeated there. **Shard 51 goes from trig-pysr-b to v2-wide, same rule as for 54/58/64/68:** only v2-wide's run counts. Written 02:14 UTC, while trig-pysr-b was still on 63.
- grid-mae's container restarted about 02:14 UTC during the second run of shard 71: the first 11 rows ran before, the other 14 after it at the stored factor (1.378).
- Shard 71 counts (1.378 -> 1.314, -5%, restart in the middle). synthesis: first try of 53 drifted (-23%), repeated. Shard 0 counts on bms-a (+9%), 36 on noise (-10%).
- **Shard 68 goes to grid-mae instead of synthesis** (synthesis has not started it; its automatic start is cancelled). Only grid-mae's run counts. Written 02:24 UTC, before the start.
- synthesis' container restarted about 02:25 UTC during the second run of shard 53: the first 16 rows ran before, the other 9 after it at the stored factor (1.422).
- Shard 54 counts on search-additive (+10%). trig-operon's void run of 58 is kept as results/newlaw_void_58_trig-operon.jsonl (asked for by the auditor as a side check; it cannot change the result).
- grid-linear: first try of shard 57 drifted (1.909 -> 1.238, -35%); the host rebooted about 02:25 UTC during the second run: the first 17 rows ran before, the last 8 after it at the stored factor (1.237).
- Shard 45: first try on v2-wide drifted (1.428 -> 1.975, +38%), repeated there. **Shard 51 goes to search-additive instead of v2-wide** (started nowhere); only search-additive's run counts. Written 02:29 UTC.
- **Moved again:** shard 45 drifted twice on v2-wide too (+38%, 1.815 -> 2.186 = +20.4%), goes to bms-a.
- Counting: 53 synthesis (restart in the middle), 48 noise (+2%), 58 bms-a (-9%), 44 srbench, 57 grid-linear, 63 trig-pysr-b.
- **Shard 51 goes to noise** (search-additive still on 64, 51 started nowhere); only noise's run counts. Written 02:40 UTC.
- Counting: 64 search-additive (-7%), 68 grid-mae (+15%).
- VOID by the rule of 02:11 UTC (their sessions had not read the request to skip): trig-operon's runs of 58 (from 02:11; first try drifted 2.461 -> 3.104, second running at 02:41) and srbench's run of 54 (from 02:30, after the counting run was pushed at 02:24).
- pysr-b started 36 at 02:50 UTC although noise had delivered it at 02:22 (my messages were read late): void, asked to stop. Counting: 45 bms-a (-12%), 67 grid-linear (+1%), 69 pysr-b (second try).
- VOID: trig-pysr-b's run of 51 (pushed 02:51 UTC, 7dfcba8; request to skip not read). Only noise's run counts, as written at 02:40, although it finishes later; nobody has opened either.
- **Auditor's decision on 51 (02:54 UTC, no file opened):** noise counts (rule committed 02:39:41, 1726006, before trig-pysr-b's push at 02:51:46). If noise drifts over 20% twice, trig-pysr-b's run counts. No more moves without the auditor's word first. (The moves of 51 at 02:29 and 02:40 had been logged but not sent to the auditor: my omission.)
- Counting: 51 noise (first run, 1.356 -> 1.355, 678150f), so trig-pysr-b's run of 51 stays void for good.
- Shard 61: first try on v2-wide drifted (2.109 -> 1.653, -22%), repeated there. pysr-b stopped its run of 36, nothing of it pushed. Void files now pushed: 54 srbench, 58 trig-operon (plus one drift file), 51 trig-pysr-b.
- **03:15 UTC: all 72 shards in, 1,800 rows, all ok, none over 125 s.** Last: 61 on v2-wide, second run (-8%). Exact files with commit and sha256: notes/new_law_files.md. 27 drift files (one of them, 58 on trig-operon, belongs to a void run), 3 void files. Rows unread until the auditor has graded.
- VOID, pushed after the list was sent: srbench's run of 64 (0d7a424, sha256 55aff9c70a8cbec3, 1.981 -> 1.796); search-additive's run counts (063be7e, 02:39 UTC). notes/new_law_files.md is left as sent. All hosts are finished.
- **GRADED (auditor, 03:30 UTC; grid-audit 27125b0): ours is behind PySR and Operon on the main measure** (squared error in range .0220 v .0065 and .0134), ahead of BMS and SISSO++. Right answers: 221 of 360 v 246 (PySR), 266 (its length pick), 220 (Operon). Exploratory: the loss is in laws with sin or cos.
- **BMS, law 850089, lost sign: cause found.** The run was repeated here after the grading (same seed, same model, same constants, error 0.20400733639187932). BMS's tree holds `pow2(-(_a5_))`; its own text form writes this as `-(_a5_) ** 2`, which Python reads as -(a5^2). BMS fits and predicts with that text, so its fitted model has -4.443. Our adapter (`m_bms`) reads `t.pr(show_pow=True)`, the tree itself, which means (-a5)^2 = +4.443. The auditor's correction is therefore the model BMS fitted. In this test all other BMS rows reproduce BMS's own training error, so only this row is affected.
  Proposal, not applied: `m_bms` should read `t.pr(show_pow=False)`, the text BMS itself evaluates. Older BMS results made with `m_bms` without the training-error check may hold the same fault (only where a square is taken directly of a negated term).
- **Correction:** srbench was not the last host running; trig-operon went on until its run of 68 was pushed. VOID: its runs of 58 and 68, renamed to results/newlaw_void_58_trig-operon.jsonl (sha256 ac77779c42349f41, unchanged from the list if ac77779c42349f41) and newlaw_void_68_trig-operon.jsonl (83072de87c555cbd), 331b419. For 68, grid-mae's run counts (pushed 02:39 UTC).
- **Shard 58, exact times:** trig-operon started it at about 02:07:51 UTC, i.e. BEFORE the rule of 02:11. That first attempt drifted (+26%, ended 02:36:04), so it could not count under the plan either; its valid attempt was pushed at 03:07:35, after bms-a's counting run (02:34). Both rules give the same choice: bms-a.
