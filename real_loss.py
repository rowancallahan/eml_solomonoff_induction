"""Where our equation loses to lasso (plain inputs) on the 129 open real sets that load here (the report uses the 117 measured ones), from STORED predictions; only small linear models on already chosen inputs are refitted.
Chain, per fold: ours -> its predictions cut to the range of the training y -> least squares on the inputs our equation uses -> lasso on these inputs -> stored lasso on all inputs.  The steps add up to the gap; the order is a choice.
usage: python real_loss.py rows OUT.json | report OUT.json    env RD, GA, BLK: checkouts of real-data and grid-audit, the exported blocks of the 21 former TEST sets"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, re, json, glob, collections, warnings, numpy as np; from multiprocessing import get_context
RD, GA, BLK, HERE = os.environ["RD"], os.environ["GA"], os.environ["BLK"], os.path.dirname(os.path.abspath(__file__)); MAP = json.load(open(f"{GA}/audit/real_test_v3fix/real_map.json"))
def blocks(q, name):  # the 21 sets: five folds of (X, y, Z, z); the held-out y is put together from the other folds' training rows
    os.environ["FROZEN"] = "graded"; sys.path.insert(0, f"{GA}/audit"); import real_folds as F; B = np.load(f"{BLK}/data_real_test/real_{q}.npz"); s = int(q) * 10; D = [[B[f"{s + k}_{a}"] for a in "XyZ"] for k in range(5)]; N = len(D[0][0]) + len(D[0][2]); f = F.folds(name, N); y = np.full(N, np.nan)
    for k in range(5): t = f != k; assert t.sum() == len(D[k][1]); assert (np.isnan(y[t]) | (y[t] == D[k][1])).all(); y[t] = D[k][1]
    assert np.isfinite(y).all(); return [(X, t, Z, y[f == k]) for k, (X, t, Z) in enumerate(D)]
def lasso(X, y, big=False):  # as real_cv.lasso; big: the auditor's rule for large wide matrices
    from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LassoCV; return make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0, **(dict(selection="random", eps=1e-2) if big else {}))).fit(X, y)
def ols(X, y): m, s = X.mean(0), X.std(0); b = np.linalg.lstsq((X - m) / s, y - y.mean(), rcond=1e-10)[0]; return lambda Z: y.mean() + (Z - m) / s @ b
def job(a):
    warnings.filterwarnings("ignore"); np.seterr(all="ignore"); name, src, R = a; out = []
    if src == 3:
        sys.path[:0] = [f"{GA}/audit", GA]; import real_grade as G; D = blocks(R["q"], name)
    else: os.chdir(RD); sys.path[:0] = [RD, RD + "/audit"]; os.environ.pop("MORE", None); os.environ |= dict(MORE="1") if src == 2 else {}; M = __import__("real_new" if src else "real_cv"); D = [M.split(name, f"f{k}") for k in range(5)]
    for k, (X, y, Z, z) in enumerate(D):
        r = R["ours"][k]; l = R["lasso"][k]; base = float(((z - y.mean()) ** 2).sum())
        if src == 3: p = np.asarray(G.val(dict(r, arm="ours"), Z)[0], float); q = G.val(dict(l, arm="lasso_min_x_own"), Z)[0]; e = r["expr"]; noise = r["noise"]; ex = bool(re.match(r"^[-\d.e+]*\*?(x\d+\*?\*?[\d.]*\*)*exp\([^()]*(\([^()]*\)[^()]*)*\)$", e))
        else: o = r["out"]["ours"]; p, e, noise = np.array(o["pred"], float), o["key"], o["noise"]; ex = e.startswith("exp: "); q = np.array(l["out"]["lasso"]["pred"], float) if l["status"] == "ok" else None
        S = sorted({int(v) - 1 for v in re.findall(r"x(\d+)", e)}); assert not S or max(S) < X.shape[1]
        ok = bool(np.isfinite(p).all()); p = p if ok else np.full(len(z), y.mean()); refit = q is None; q = lasso(X, y, True).predict(Z) if refit else q; assert np.isfinite(q).all()
        out_ = ((Z[:, S] < X[:, S].min(0)) | (Z[:, S] > X[:, S].max(0))).any(1) if S else np.zeros(len(z), bool)
        P = dict(lasso_cut=np.clip(q, y.min(), y.max()), ours=p, cut=np.clip(p, y.min(), y.max()), ols=ols(X[:, S], y)(Z[:, S]) if S else np.full(len(z), y.mean()), lasso_S=lasso(X[:, S], y).predict(Z[:, S]) if S else np.full(len(z), y.mean()), lasso=q)
        w = {m: (v - z) ** 2 for m, v in P.items()}; out.append(dict(set=name, src=src, fold=k, n=len(y), p=X.shape[1], k=len(S), base=base, ok=ok, refit=refit, noise=noise, exp=ex, eq=e[:300], nout=int(out_.sum()), nz=len(z), sse={m: float(v.sum()) for m, v in w.items()}, sse_out={m: float(v[out_].sum()) for m, v in w.items()}, ymax=float(np.abs(p - y.mean()).max() / y.std())))
    print(name, flush=True); return out
def jobs():
    J = []
    for d, src in (("real_cv", 0), ("real_new", 1), ("real_more", 2)):
        G = collections.defaultdict(lambda: dict(ours={}, lasso={})); first = ("grid-mae-b", "trig-pysr-b", "trig-operon-b"); fs = sorted(glob.glob(f"{RD}/results/{d}/*.jsonl"), key=lambda f: (first.index(b) if (b := os.path.basename(f)[:-6]) in first else -1, f))
        for f in fs:
            for r in map(json.loads, open(f)):
                if r["split"][0] == "f" and r["method"] in ("ours", "lasso"): G[r["dataset"]][r["method"]].setdefault(int(r["split"][1]), r)
        J += [(n, src, dict(v)) for n, v in G.items() if n not in ("uci_yacht", "uci_auto_mpg", "nutrimouse", "bristle3", "tpod")]  # these five do not load here
    for q, n in MAP.items():
        R = dict(q=q, ours={}, lasso={})
        for f in glob.glob(f"{HERE}/results/real_test/real_*_real_{q}_?.jsonl"):
            for r in map(json.loads, open(f)):
                for m, c in (("ours", r.get("method") == "ours"), ("lasso", r.get("arm") == "lasso_min_x_own")):
                    if c: R[m][r["seed"] % 10] = dict(r, dir=os.path.dirname(f))
        J.append((n, 3, R))
    assert all(len(j[2][m]) == 5 for j in J for m in ("ours", "lasso")); return J
if __name__ == "__main__":
    if sys.argv[1] == "rows":
        J = jobs(); print(len(J), "sets")
        with get_context("spawn").Pool(4, maxtasksperchild=1) as P: json.dump([r for v in P.imap_unordered(job, J, chunksize=1) for r in v], open(sys.argv[2], "w"))
    if sys.argv[1] == "report":
        sys.path.insert(0, f"{GA}/audit"); import posterior as PO; sys.path.insert(0, RD); from real_table import SIM; NO = SIM | {"auction_verification", "degelder"}; A = [r for r in json.load(open(sys.argv[2])) if r["set"] not in NO]; C = ["ours", "cut", "ols", "lasso_S", "lasso"]
        by = collections.defaultdict(list); [by[r["set"], r["src"]].append(r) for r in A]; assert all(len(v) == 5 for v in by.values())
        E = lambda v, f: min(1., sum(f(r) for r in v) / sum(r["base"] for r in v)); iv = lambda d: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*np.percentile(PO.error(d), [50, 2.5, 97.5]))
        T = [v for k, v in by.items() if k[1] == 3]; print("check, 19 former TEST sets:", {m: round(np.mean([E(v, lambda r: r["sse"][m]) for v in T]), 4) for m in ("ours", "lasso")})
        big = lambda v: max(r["p"] for r in v) > 50; wide = lambda v: any(r["p"] >= r["n"] / 5 for r in v); L = list(by.values())
        G = [("all", L), ("p > 50", [v for v in L if big(v)]), ("p <= 50", [v for v in L if not big(v)]), ("p >= N/5", [v for v in L if wide(v)]), ("former TEST", T), ("former TEST, p > 50", [v for v in T if big(v)])]
        print("\n| sets | n | ours | lasso | gap | cut to the y range | terms, curves -> least squares, same inputs | shrinkage, same inputs | inputs left out |\n|" + "---|" * 9)
        for t, V in G: M = np.array([[E(v, lambda r: r["sse"][m]) for m in C] for v in V]); d = M[:, :-1] - M[:, 1:]; print(f"| {t} | {len(V)} | {M[:, 0].mean():.3f} | {M[:, -1].mean():.3f} | {iv(M[:, 0] - M[:, -1])} | " + " | ".join(iv(c) for c in d.T) + " |")
        c = lambda v, m: E(v, lambda r: r["sse"][m]); [print(f"cut to the y range, {t}: lasso falls by {iv([c(v, 'lasso') - c(v, 'lasso_cut') for v in V])}; gap with both cut {iv([c(v, 'cut') - c(v, 'lasso_cut') for v in V])}") for t, V in G]
        F = dict(exp_output=lambda r: r["exp"], lognormal_noise=lambda r: r["noise"] == "lognormal", lognormal_linear=lambda r: r["noise"] == "lognormal" and not r["exp"], normal_noise=lambda r: r["noise"] != "lognormal", no_input=lambda r: r["k"] == 0, not_finite=lambda r: not r["ok"], few=lambda r: r["k"] <= 5, beyond=lambda r: r["ymax"] > 10)
        print("\nour error if in these folds the prediction of lasso stood in place of ours\n| folds | sets | folds with it | error falls by, all | p > 50 |\n|" + "---|" * 5)
        for f, g in F.items():
            D = [[E(v, lambda r: r["sse"]["ours"]) - E(v, lambda r: r["sse"]["lasso" if g(r) else "ours"]) for v in V] for V in (L, G[1][1])]; print(f"| {f} | {sum(any(map(g, v)) for v in L)} | {sum(map(g, A))} of {len(A)} | {iv(D[0])} | {iv(D[1])} |")
        D = [[E(v, lambda r: r["sse"]["ours"]) - E(v, lambda r: r["sse"]["ours"] - r["sse_out"]["ours"] + r["sse_out"]["lasso"]) for v in V] for V in (L, G[1][1])]; print(f"| rows outside the box of our inputs | {sum(any(r['nout'] for r in v) for v in L)} | {sum(r['nout'] for r in A)} of {sum(r['nz'] for r in A)} rows | {iv(D[0])} | {iv(D[1])} |")
        print("\nworst sets"); print("| set | src | N | p | inputs used | " + " | ".join(C) + " | exp | lognormal |"); [print(f"| {v[0]['set'][:30]} | {v[0]['src']} | {v[0]['n']} | {v[0]['p']} | {[r['k'] for r in v]} | " + " | ".join(f"{E(v, lambda r: r['sse'][m]):.3f}" for m in C) + f" | {sum(r['exp'] for r in v)} | {sum(r['noise'] == 'lognormal' for r in v)} |") for v in sorted(L, key=lambda v: E(v, lambda r: r['sse']['lasso']) - E(v, lambda r: r['sse']['ours']))[:26]]
