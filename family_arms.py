"""python family_arms.py BLOCKDIR OUT.jsonl ROWS.jsonl ..  -> rows for audit/family_grade.py, one per arm.  GA = checkout of grid-audit (its pysr_pick.py and operon_pick.py make the picks).
Uses X and y of the exported files only, no generator.  Arms: ours; pysr, pysr_pick; operon (MDL at the estimated noise), operon_default (MDL at sd 1); *_big: size limit 120.  A set with two rows of one method stops the script."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, hashlib, numpy as np; sys.path[:0] = [os.environ["GA"] + "/audit", os.environ["GA"]]
import pysr_pick as PP, operon_pick as OP; from multiprocessing import Pool
NAMES = dict(ours=("ours",), pysr=("pysr", "pysr_pick"), operon=("operon", "operon_default"))
def files(d):  # seed -> file; every file must be the exported one
    o = {}
    for p in glob.glob(f"{d}/*_sha256.json"):
        for n, h in json.load(open(p)).items(): assert hashlib.sha256(open(f"{d}/{n}", "rb").read()).hexdigest() == h["file"], n; o |= {int(k.split("_")[0]): (f"{d}/{n}", h["file"][:16]) for k in np.load(f"{d}/{n}").files}
    return o
def arms(a):
    r, (p, h) = a; assert r["block"] == h, (r["seed"], "row from another file"); b = r["method"].removesuffix("_big"); q = r["method"][len(b):]; o = {k: r[k] for k in ("seed", "status", "secs", "host")}
    if r["status"] != "ok": return [o | dict(arm=n + q, expr=None) for n in NAMES[b]]
    Z = np.load(p); X, y, f = Z[f"{r['seed']}_X"], Z[f"{r['seed']}_y"], r.get("front")
    E = [r["expr"]] if b == "ours" else [r["expr"], f[PP.pick(X, y, f)]["expr"]] if b == "pysr" else [f[OP.pick(X, y, f, sd=s)["mdl"]]["expr"] for s in (None, 1.)]
    return [o | dict(arm=n + q, expr=e) for n, e in zip(NAMES[b], E)]
if __name__ == "__main__":
    B = files(sys.argv[1]); R = [json.loads(l) for p in sys.argv[3:] for l in open(p)]; assert len({(r["seed"], r["method"]) for r in R}) == len(R), "a set was run twice"; M = {r["method"] for r in R}; S = {r["seed"] for r in R}; print(len(S), "sets,", sorted(M), "missing rows:", len(S) * len(M) - len(R))
    with Pool(4) as P, open(sys.argv[2], "w") as f: [f.write(json.dumps(q) + "\n") for o in P.imap(arms, [(r, B[r["seed"]]) for r in R], chunksize=4) for q in o]
