# rand-bench handover

## Done
- `bench_rand.py`: sim_rand / rand_classic generators, noise and function families, holdout-manifest assert (sha f88a9b1d; name / truth / seed overlap 0), v2 runner (domain rule), lasso and lasso+pairs baselines (pairs only for p ≤ 50), stub rows for over-budget draws.
- 300 sim_rand draws (seeds 0–299) and 120 rand_classic draws (seeds 50000–50119), all with **v2 code fbadc8b** (graph_eml.py / bench_unified.py unmodified). Results: `results/rand_rand.jsonl`, `results/rand_classic.jsonl`. Tables: `notes/rand_bench.md` (`python rand_report.py`).
- Budget per draw: 300 s wall (`timeout 300`), 4.5 GB address space (`ulimit -v 4500000`), single-thread BLAS. Over budget → stub row with `status` = `timeout` or `exitN`, counted as a v2 failure, baselines still run.
- Run history:
  1. Pass 1 (3–4 workers) had multithreaded BLAS until ~19:55 UTC (bench_rand imported numpy before the thread env; fixed in bench_rand.py).
  2. All 100 pass-1 failures (`results/rand_handover/fail.txt`, `jobs_fail.txt`) were rerun single-threaded with the same budget; 8 finished.
  3. Pass-1 failed rows are kept in `results/rand_handover/first_pass_failed_rows.jsonl`; the final rows are in `results/rand_*.jsonl`.
- Final failures: 92/420 = 50 timeouts + 42 exit1. The exit1 stderr tails are in `results/rand_handover/exit1_stderr_tails.jsonl`: **40 MemoryError** (cap hit, in deep's `dfast`) and **2 TypeError** (the empty-greedy-path crash fixed in graph-v2 7f6ec0d).

## Commands
- One draw: `bash rand_drive.sh GEN SEED OUTDIR` (GEN = rand | classic). It skips existing output, and on failure writes `python bench_rand.py stub GEN SEED STATUS`.
- Job lists: `results/rand_handover/jobs.txt` (interleaved rand / classic), `jobs_rev.txt`, `jobs_fail.txt`.
- Run: `xargs -P 3 -L 1 sh -c "bash rand_drive.sh \$0 \$1 OUTDIR" < jobs.txt`, then `cat OUTDIR/rand_*.jsonl > results/rand_rand.jsonl` (same for classic), then `python rand_report.py`.
- `results/rand_handover/runall.sh` is the first, unbudgeted SHARD driver (OOM-killed; superseded).

## Left (moved to the new session)
- Rerun the 2 TypeError exit1 rows at graph-v2 7f6ec0d and label them 7f6ec0d (`typeerror: true` in exit1_stderr_tails.jsonl).
- VAL flag: DEV 0–899,999 by default; VAL only behind an explicit flag, asserting sim_rand 900,000–900,199 and rand_classic 900,000–900,099; `results/rand_val_log.jsonl`. Not implemented: bench_rand.py still asserts seed < 1e5.
- Profile one hung Poisson/NB draw at p = 50 (py-spy or cProfile, 60 s). Not done.
- PySR via `pip install pysr` (Julia from julialang-s3.julialang.org), 60 s per draw. Not done.
- Tally of timeouts / OOM by family, N and p: partly in notes/rand_bench.md (by noise family, N and p); a function-family breakdown of failures is not yet tabulated.
