"""Exit when a column (method x suite) becomes complete or a complete column changes its source file.  cd grid-linear checkout; python watch.py"""
import os, sys, time, subprocess, collections, json; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A
def state():
    A.has.cache_clear(); D = collections.defaultdict(list); [D[r[0], r[1]].append(r[5]) for r in A.rows()]
    return {k: sorted(set(v)) for k, v in D.items() if len(v) == A.N[k[1]]}
old = state(); print("complete columns", len(old), flush=True)
while True:
    time.sleep(180); subprocess.run(["git", "fetch", "-q", "origin"], check=True); new = state(); d = {str(k): (old.get(k), new.get(k)) for k in set(old) | set(new) if old.get(k) != new.get(k)}
    if d: print(json.dumps(d, indent=1)); break
