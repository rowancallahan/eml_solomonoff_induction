"""Rerun of the frozen version on opened sets, only to read the line on many small effects and the near-tie note, which the sealed rows did not store.  No grade changes.
usage: NL=.. DRV=<folder of family_drive.py e5a20f5939f5bb97> $NL/py/bin/python line_rerun.py BLOCKDIR TAG OUT.jsonl      resumable"""
import os, sys; sys.path.insert(0, os.environ["DRV"]); import family_drive as W, json, glob, multiprocessing as mp, numpy as np; from multiprocessing.pool import ThreadPool
def one(a):
    f, s, F = a; os.chdir(f"{W.WT}/{W.NEXT}"); sys.path[0] = os.getcwd(); import bench_unified as U; keep, fit0 = [], getattr(U, "fit0", U.fit); U.fit0 = fit0
    def fit(*q, **k): keep.append(fit0(*q, **k)); return keep[-1]
    U.fit = fit; Z = np.load(f); r = W.ours()(Z[f"{s}_X"], Z[f"{s}_y"], s, W.BUDGET * F); d = keep[-1][1]
    return dict(seed=s, expr=r["expr"], n_scored=r["n_scored"], noise=r["noise"], lead=d["dense"][1], near=d.get("near", []), say=d["say"].split("\n")[-1])
if __name__ == "__main__":
    d, tag, out = sys.argv[1:]; W.setup(); J = [(os.path.abspath(f), int(k[:-2])) for f in sorted(glob.glob(f"{d}/{tag}_??.npz")) for k in np.load(f).files if k.endswith("_X")]; have = {json.loads(l)["seed"] for l in open(out)} if os.path.exists(out) else set(); F = W.cal(ThreadPool(4)); print("host factor", F, len(J), "sets,", len(have), "there", flush=True)
    with mp.get_context("spawn").Pool(4, maxtasksperchild=1) as P:
        for r in P.imap_unordered(one, [(f, s, F) for f, s in J if s not in have]): open(out, "a").write(json.dumps(r) + "\n"); print(r["seed"], flush=True)
    print("DONE", W.cal(ThreadPool(4)) / F)
