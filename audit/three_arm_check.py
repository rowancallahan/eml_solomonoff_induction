"""Independent check of the three-arm test (branch synthesis, bench_final.py).  Run in a checkout of synthesis.  Every error is computed again from the stored trees and constants on rebuilt data; the marks are then evaluated from the text of the commits, not with the runner's report."""
import os, sys, json, subprocess, types
from fractions import Fraction
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.getcwd()); import numpy as np, multiprocessing, bench_final as F, bench_unified as U
R = [json.loads(l) for k in range(7) for l in open(f"results/final_{k}.jsonl")]; R = [r for r in R if "KeyError: 'poisson'" not in r["status"]]; K = [(r["seed"], r["arm"], r["ans"]) for r in R]
def again(s):
    D = F.data(s); med = np.median(D["y"]); out = []
    for r in R:
        if r["seed"] != s or r["status"] != "ok": continue
        st = types.SimpleNamespace(top=r["top"], trees=eval(r["trees"], dict(Fraction=Fraction)), v=np.array(r["v"])); q = []
        for Z, f in ((D["Xt"], D["ft"]), (D["Xe"], D["fe"])): p = U.pred(st, Z); k = np.isfinite(f); q.append(1. if not np.isfinite(p[k]).all() else min(1., float(((p[k] - f[k]) ** 2).mean() / ((med - f[k]) ** 2).mean())))
        lin = r["group"] in ("few", "many", "dense"); out.append((s, r["arm"], r["ans"], abs(q[0] - r["mse_in"]), abs(q[1] - r["mse_ex"]), (sorted(j for j in (t[1] if isinstance(t, tuple) and t[0] == "x" else t for t in st.trees) if isinstance(j, int)) == sorted(D["truth"]["inputs"]) and len(st.trees) == len(D["truth"]["inputs"])) if lin else None, r["right"]))
    return out
if __name__ == "__main__":
    T = [F.OFF[g] + i for g in F.SIZE for i in range(F.SIZE[g])]; print(len(R), "rows,", len(set(K)), "different; draws", len({k[0] for k in K}), "of", len(T), "| not ok:", [(r["seed"], r["arm"], r["status"][:60]) for r in R if r["status"] != "ok"], "| code", {r["arm"]: r["code"][:7] for r in R}, {(r["arm"], r["code"][:7]) for r in R})
    B = {r["seed"]: r for r in R if (r["arm"], r["ans"]) == ("B", "full")}; C = {r["seed"]: r for r in R if (r["arm"], r["ans"]) == ("C", "full")}; A = B | {r["seed"]: r for r in R if (r["arm"], r["ans"]) == ("B", "nodense")}; assert set(A) == set(B) == set(C) == set(T); print("an example of stored trees:", next(r["trees"] for r in R if r["group"] == "few" and len(r["trees"]) > 8)[:80])
    with multiprocessing.Pool(3) as P: Q = [q for o in P.imap_unordered(again, T) for q in o]
    print("errors again:", len(Q), "largest difference in range %.1e, beyond %.1e" % (max(q[3] for q in Q), max(q[4] for q in Q)), "| linear 'right' differs:", sum(q[5] is not None and q[5] != q[6] for q in Q))
    G = lambda *g: [s for s in T if A[s]["group"] in g]; ch = lambda X, g, k="mse_in": np.mean([X[s][k] for s in G(*g)]) / np.mean([A[s][k] for s in G(*g)]) - 1; dr = lambda X, g: sum(X[s]["right"] for s in G(*g)) - sum(A[s]["right"] for s in G(*g))
    for n, X in (("B", B), ("C", C)):
        for m, g, lim, loss in (("1", ("many", "dense"), -.10, None), ("2", ("few",), .02, 1), ("3", ("near",), .02, 1), ("4", ("classic",), .02, 1), ("5", ("rand", "wide"), .02, 2), ("6", ("mixed",), .02, 1)):
            e = [ch(X, g)] + [ch(X, g, "mse_ex")] * (m == "3"); print(n, "mark", m, "PASS" if max(e) <= lim and (loss is None or dr(X, g) >= -loss) else "FAIL", "| change in error", " ".join(f"{q:+.2%}" for q in e), "| limit", f"{lim:+.0%}", "| right", f"{dr(X, g):+d}", "allowed", loss and -loss)
    for n, X in (("B", B), ("C", C)): print(n, "near: draws that differ from A", [(s, A[s]["kind"], f"{A[s]['mse_in']:.1e}->{X[s]['mse_in']:.1e}", X[s]["all_inputs"]) for s in G("near") if abs(A[s]["mse_in"] - X[s]["mse_in"]) > 1e-9])
