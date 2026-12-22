"""python any_batch.py RUNS.tsv REF HOST_FACTOR OUT_DIR  (cwd = grid-mae checkout with the code under test): anytime.py on each run (suite, case, seed per line; a line with one field: real_any.py on that data set), env PAR (default 4) in parallel, each fit with max_gb = env TOTAL_GB (default 14) / PAR,
9 GB address space, hard stop at 1.5 x the limit. A run that returns nothing is a row with status timeout / oom / crash."""
import sys, os, json, subprocess, resource; from multiprocessing.pool import ThreadPool
runs = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]; ref, F, D, PAR = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(os.environ.get("PAR", 4)); os.makedirs(D, exist_ok=True)
def go(a):
    i, (s, c, k) = a[0], (a[1] + [None, None])[:3]; p = subprocess.run(["bash", "-c", f'ulimit -v 9000000; exec timeout {int(1.5 * ref * F)} "$@"', "_", sys.executable, *(["real_any.py", s] if c is None else ["anytime.py", s, c, k]), str(ref), str(F)], capture_output=True, text=True, env=os.environ | dict(MAX_GB=str(float(os.environ.get("TOTAL_GB", 14)) / PAR)))
    r = json.loads(p.stdout) if p.returncode == 0 else dict(suite=s, case=c, seed=k and int(k), ref=ref, status="timeout" if p.returncode == 124 else "oom" if "MemoryError" in p.stderr else "crash", err=p.stderr[-600:])
    open(f"{D}/{i}.jsonl", "w").write(json.dumps(r) + "\n"); return r
with ThreadPool(PAR) as P: R = P.map(go, enumerate(runs), chunksize=1)
print(len(R), "runs | no answer", sum("status" in r for r in R))
