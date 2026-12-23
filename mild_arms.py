"""python mild_arms.py OUT.jsonl ROWS.jsonl ..  -> rows for audit/family_grade.py, one per arm.  GA = checkout of grid-audit.
Picks are the auditor's (pysr_pick.py, operon_pick.py), as in the new-law test: pysr, pysr_pick, operon (MDL at the estimated noise), operon_default (MDL at sd 1); *_big: size limit 120.  Rows of 'ours' of several hosts: the first file given counts."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json; sys.path[:0] = [os.environ["GA"] + "/audit", os.environ["GA"]]
import family as F, pysr_pick as PP, operon_pick as OP; from multiprocessing import Pool
def arms(r):
    b = r["method"].removesuffix("_big"); q = r["method"][len(b):]; o = {k: r[k] for k in ("seed", "status", "secs", "host")}; N = {"ours": ["ours"], "pysr": ["pysr", "pysr_pick"], "operon": ["operon", "operon_default"]}[b]
    if r["status"] != "ok": return [o | dict(arm=n + q, expr=None) for n in N]
    D = F.draw(r["seed"]); X, y, f = D["X"], D["y"], r.get("front")
    E = dict(ours=lambda: [r["expr"]], pysr=lambda: [r["expr"], f[PP.pick(X, y, f)]["expr"]], operon=lambda: [f[OP.pick(X, y, f, sd=s)["mdl"]]["expr"] for s in (None, 1.)])[b]()
    return [o | dict(arm=n + q, expr=e) for n, e in zip(N, E)]
if __name__ == "__main__":
    R = {}; [R.setdefault((r["seed"], r["method"]), r) for p in sys.argv[2:] for r in map(json.loads, open(p))]
    with Pool(2) as P, open(sys.argv[1], "w") as f: [f.write(json.dumps(q) + "\n") for o in P.imap(arms, R.values()) for q in o]
