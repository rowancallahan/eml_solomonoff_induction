"""Every PySR and Operon pick, computed on the training inputs, gives the error its front states (within 1%; Operon also in Float32).  usage, in the grid-linear checkout: pick_check.py BLOCKDIR ROWS.jsonl.."""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import json, glob, multiprocessing, numpy as np, pysr_pick as PP, operon_pick as OP, new_law_run as NR
def one(a):
    r, p = a; Z = np.load(p); X, y, f = Z[f"{r['seed']}_X"], Z[f"{r['seed']}_y"], r["front"]; b = r["method"].removesuffix("_big"); I = [PP.pick(X, y, f)] if b == "pysr" else [OP.pick(X, y, f, sd=s)["mdl"] for s in (None, 1.)]
    return [(r["seed"], r["method"], i, bool(NR.reproduces(dict(method=b, expr=f[i]["expr"], mse_train=f[i]["loss" if b == "pysr" else "mse"]), dict(X=X, y=y)))) for i in I]
if __name__ == "__main__":
    B = {int(k.split("_")[0]): p for p in glob.glob(sys.argv[1] + "/*.npz") for k in np.load(p).files if k.endswith("_X")}; J = [(r, B[r["seed"]]) for p in sys.argv[2:] for r in map(json.loads, open(p)) if r["method"] != "ours" and r["status"] == "ok"]
    with multiprocessing.Pool(4) as P: Q = [q for o in P.imap_unordered(one, J, chunksize=2) for q in o]
    print(len(Q), "picks; not as stated:", [q[:3] for q in Q if not q[3]])
