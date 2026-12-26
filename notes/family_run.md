# Sealed family test with final-v3: how the hosts run it
The owner's word, 25 December, as relayed by the coordinating session: "Ok seal and run final comparison". Frozen: branch final-v3, 9990795c = a331ec8 + main_next3.patch cddf69f06966f71e. 560 data sets: test1 (360), breadth (100), dense (100); 28 files, 112 shards of 5 sets, each once with ours, Operon, PySR 30 and PySR 120 (job sym) and once with the linear packages (job lin). Data, truths and grading are the auditor's.
**Nobody opens rows before the auditor grades.** This file and the first version of notes/family_shards.tsv are written before any fit.

**Hosts:** 28 with 4 shards each (4 x sym, 4 x lin, 20 data sets), final-01 .. final-28; final-29 and final-30 are spares for shards that move. sym and lin of a shard are on one host, right after each other; they need not be, because every job measures the host's speed itself. 4 fits side by side, as frozen. Expected: about 1.5 h with the set-up, up to 2.5 h where a shard drifts.

## One host
In a checkout of the host's OWN branch; the branch has the name the list uses for the host. As a tracked background task:

    git fetch -q origin synthesis && git show FETCH_HEAD:family_host.sh > /tmp/family_host.sh && bash /tmp/family_host.sh HOST

- It fetches what a shallow clone lacks, installs Python packages, Julia 1.13.5, PySR, Operon and the R packages from pinned lists (about 10 to 25 minutes), checks our version by the hash of every changed file, then takes its shards from the list one by one and pushes each.
- **The work runs detached; the command only watches.** If the task is stopped after 2 hours, give the same command again: it watches on, or starts the work again if it is gone. Finished fits are kept. A second start while the first is alive starts nothing, and if the work dies the command ends with an error. Never start anything else on the host.
- "ALL SHARDS DONE" = finished. A host whose shards are all pushed, and a spare, waits for more until the list has the line END; its log then says nothing new. That is no fault.

## Drift, moving a shard
- Speed is measured before and after each shard (4 reference jobs side by side). Over 20% apart: the rows go to a .drift file, which never counts, and the whole shard runs again with every method. Twice: the host leaves it ("MOVED").
- **A shard moves only if its host has not started it, has drifted twice on it, or has gone. The move is written into the list before the new host starts. Only rows of the host named in the list count.** No other reason, and never a result: nobody has seen one. A crash, a memory stop or an overrun of a method is that method's failure and is never repeated.
- "Gone" = no push and no answer of its session for an hour. Its unfinished rows are lost and don't count.
- sym and lin of a shard are separate jobs and may move apart.
- Only the session synthesis changes the list, one commit per change, with the reason.

## A runner reports
Only: (1) "SHARDS START" with the time, or the last 30 lines of the log if the set-up stops; (2) every "MOVED"; (3) "THE WORK STOPPED WITHOUT BEING DONE" if it comes twice at the same place; (4) "ALL SHARDS DONE", or idle. Not: equations, errors, comparisons of methods. No change of any file, no repeat of a single fit.

## Collecting
`python family_collect.py status` counts from the branches; `collect DIR` stops unless all 224 jobs are there from the hosts named, with the frozen drivers, every row once and no drift; it writes the files and their hashes for the auditor. Neither shows an equation or an error.

## Course of the run
- **25 December, 18:22 to 26 December, 01:37 UTC: nothing ran.** The new hosts could not download Julia (address blocked by the network settings); no fit was made. The owner allowed julialang-s3.julialang.org; no file was changed; all hosts were started again.
- **26 December, 02:15 UTC: the owner asked for at most 15 sessions at a time.** The coordinating session archived 18 hosts at about 02:17 (01 04 06 09 10 13 15 16 17 19 21 to 28; the spares 29 and 30 before) and kept ten (02 03 05 07 08 11 12 14 18 20), chosen by the number of pushed jobs only. These hosts have gone by the owner's order, not by the one-hour rule. **No result was known to anybody.** Jobs already pushed without drift stay with the host that made them; every other job of the archived hosts moved to the ten in one commit, evenly by the work left; their unfinished rows are lost and do not count.
- **26 December, 04:24 UTC: sym breadth_01 1/4 drifted twice on final-07** (its two .drift files do not count) and moved to final-05, which had finished all its own jobs.
- **26 December, 04:49 UTC: all 224 jobs in**, 560 data sets, every method on every set. Collected by family_collect.py into results/family_test (hashes in sha256.json); each row's block hash equals the frozen export. One fit not ok: a crash of ours, counted as our failure, not repeated. Side group (BMS, SISSO++): on the branches search-additive and final-11. No row was opened before the grading.
