"""python family_arms.py BLOCKDIR OUT.jsonl ROWS.jsonl ..  -> rows for audit/family_grade.py, one per arm.  GA = checkout of grid-audit (its pysr_pick.py and operon_pick.py make the picks).
Uses X and y of the exported files only, no generator.  Arms: ours, ours_own (one equation, errors only; if the row has expr_own); pysr, pysr_pick; operon (MDL at the estimated noise), operon_default (MDL at sd 1); *_big: size limit 120.  Stops at a set with two rows of one method, a row from another file, an ok row without its front.
default_reproduces: the package's DEFAULT equation gives its own training error (1%; Operon also in Float32, as it computes).  Not a check of the picked equation: that is audit/pick_check.py on grid-audit; exceptions are listed, the auditor settles them before the grading."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, hashlib, numpy as np; sys.path[:0] = [os.environ["GA"] + "/audit", os.environ["GA"]]
import pysr_pick as PP, operon_pick as OP, new_law_run as NR; from multiprocessing import Pool
NAMES = dict(ours=("ours",), pysr=("pysr", "pysr_pick"), operon=("operon", "operon_default"))
def files(d):  # seed -> file; every file must be the exported one
    o = {}
    for p in glob.glob(f"{d}/*_sha256.json"):
        for n, h in json.load(open(p)).items(): assert hashlib.sha256(open(f"{d}/{n}", "rb").read()).hexdigest() == h["file"], n; o |= {int(k.split("_")[0]): (f"{d}/{n}", h["file"][:16]) for k in np.load(f"{d}/{n}").files}
    return o
def arms(a):
    r, (p, h) = a; assert r["block"] == h, (r["seed"], "row from another file"); b = r["method"].removesuffix("_big"); q = r["method"][len(b):]; o = {k: r[k] for k in ("seed", "status", "secs", "host")}
    if r["status"] != "ok": return [o | dict(arm=n + q, expr=None) for n in NAMES[b]]
    Z = np.load(p); X, y, f = Z[f"{r['seed']}_X"], Z[f"{r['seed']}_y"], r.get("front"); assert b == "ours" or f, (r["seed"], r["method"], "no front")
    E = [r["expr"]] if b == "ours" else [r["expr"], f[PP.pick(X, y, f)]["expr"]] if b == "pysr" else [f[OP.pick(X, y, f, sd=s)["mdl"]]["expr"] for s in (None, 1.)]
    same = bool(NR.reproduces(r | dict(method=b), dict(X=X, y=y)))
    return [o | dict(arm=n + q, expr=e, size=r["size"], default_reproduces=same) for n, e in zip(NAMES[b], E)] + ([o | dict(arm="ours_own", own=dict(expr=r["expr_own"]), default_reproduces=same)] if "expr_own" in r else [])
if __name__ == "__main__":
    B = files(sys.argv[1]); R = [json.loads(l) for p in sys.argv[3:] for l in open(p)]; assert len({(r["seed"], r["method"]) for r in R}) == len(R), "a set was run twice"; M = {r["method"] for r in R}; S = {r["seed"] for r in R}; print(len(S), "sets,", sorted(M), "missing rows:", len(S) * len(M) - len(R))
    with Pool(4) as P, open(sys.argv[2], "w") as f: Q = [q for o in P.imap(arms, [(r, B[r["seed"]]) for r in R], chunksize=4) for q in o]; f.write("".join(json.dumps(q) + "\n" for q in Q))
    print(len(Q), "rows; not ok:", [(q["seed"], q["arm"], q["status"]) for q in Q if q["status"] != "ok"], "| DEFAULT equation does not give the package's training error:", [(q["seed"], q["arm"]) for q in Q if q.get("default_reproduces") is False])
