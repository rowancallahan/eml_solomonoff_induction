"""First three methods per suite by right (complete columns; v2 columns at 120 s).  python ranking.py [older audit_cells.jsonl]: prints only what changed"""
import json, sys, os, collections
P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/audit_cells.jsonl"); V = ("v2", "v2_new", "combined")
def rank(f):
    D = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in map(json.loads, open(f)):
        if r["method"] in ("v2", "v2_new", "v2_600", "v2_new_600", "operon_default", "operon_default_600"): continue  # side row (Operon's own pick), or history: our one column is "combined" on every suite (decided before classic, wide, new_forms, poisson)
        if r["complete"] and not r["suite"].startswith("random_"): D[r["suite"] + (" 600 s" if "_600" in r["method"] else "")][r["right_120s"] if r["method"] in V else r["right"]].append(r["method"])
    return {s: [(n, sorted(d[n])) for n in sorted(d, reverse=True)[:3]] for s, d in D.items()}
A = rank(P); B = rank(sys.argv[1]) if len(sys.argv) > 1 else {}
for s in A:
    if A[s] != B.get(s): print(s, A[s], "| before", B.get(s, "-"))
