"""Grades the run on the real sets (notes/real_test_plan.md).  Held-out y come from the auditor's own checkout RD of real-data, not from the block files.
usage: real_grade.py grade BLOCKDIR TAG RD OUT.json ARMS.jsonl ROWS.jsonl ..   ARMS: family_arms.py's rows (ours, PySR, Operon); ROWS: real_lin, real_tab, real_side rows with their _own files beside them, and real_sym rows, of which only ours is read, as arm ours+line: "many small effects" where that line leads, else the equation (secondary).  TEST needs FROZEN.  --trial: folds that no arm has are left out
       real_grade.py report OUT.json [MEASURED.txt]     tables; with the list of measured sets the claims rest on these alone
Set error = held-out squared (absolute) error over all folds / that of the training means (medians), capped at 1.  A fold counts as the training mean (median) if the fit failed, was late (over LATE = 135 s: the search ends at 120, packages need some seconds more on wide sets; not TabPFN), or is not finite somewhere."""
import os, sys, json, glob, collections, multiprocessing, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
LATE = 135.
def val(r, Z):  # -> predictions for the held-out inputs, size of the equation
    import sympy as sp, new_law_run as R, family_block as FB
    if r["arm"] == "ours+line" and r["lead"] > 0: d = r["dense"]; v = d["b0"] + Z @ np.array(d["b"]); return np.exp(v) if d["ln"] else v, None
    if r["arm"].endswith("_own"):
        with np.load(os.path.join(r["dir"], r["own"].get("file") or r["own"]["pred"])) as f:
            if "pred" in r["own"]: return f[f"{r['seed']}|{r['arm']}|out"], None
            return FB.predict({k: f[f"{r['seed']}|{r['arm']}|{k}"] for k in ("c", "coef", "kind", "i", "j", "w")}, Z), None
    xs = sp.symbols(f"x1:{Z.shape[1] + 1}", real=True); e = R.parse(r["expr"], "", xs); assert e.free_symbols <= set(xs); J = sorted(xs.index(q) for q in e.free_symbols)
    return np.broadcast_to(np.asarray(sp.lambdify([xs[j] for j in J], e, ["numpy", "scipy"])(*Z[:, J].T)), len(Z)), sum(1 for _ in sp.preorder_traversal(e))
def one(a):
    r, p, z, m, md = a; Z = np.load(p)[f"{r['seed']}_Z"]; tab = r["arm"].startswith("tabpfn"); v, n = None, None
    with np.errstate(all="ignore"):
        if r["status"] == "ok" and (tab or r["secs"] <= LATE): v, n = val(r, Z)
    ok = v is not None and np.isrealobj(v) and v.shape == z.shape and bool(np.isfinite(v).all()); v = np.asarray(v, float) if ok else None
    return dict(seed=r["seed"], arm=r["arm"], ok=ok, size=n, sq=float(((v - z) ** 2).sum()) if ok else None, ab=float(np.abs(v - z).sum()) if ok else None, status=r["status"], secs=r["secs"])
def ridge(p, s):  # family_floor.py's ridge: penalty by 5-fold cross-validation inside the training rows
    import family_floor as FL; D = np.load(p); return FL.ridge_cv(dict(X=D[f"{s}_X"], y=D[f"{s}_y"], Xt=D[f"{s}_Z"], Xe=D[f"{s}_Z"][:1]), s)["Xt"]
def truth(d, tag, rd):  # -> seed -> (file, held-out y, training mean, training median, set); the export is checked against the cleaned set
    back = os.getcwd(); d = os.path.abspath(d); sys.path[:0] = [rd, rd + "/audit"]; os.chdir(rd); import real_sets as S, real_folds as F; T = {}
    for q, n in json.load(open(f"{d}/{tag}_map.json")).items():
        X, y, _ = S.load(n); f = F.folds(n, len(y)); p = f"{d}/{tag}_{q}.npz"; B = np.load(p)
        for k in range(5): s, t = int(q) * 10 + k, f != k; c = B[f"{s}_c"]; assert np.array_equal(B[f"{s}_y"], y[t]) and np.array_equal(B[f"{s}_X"], X[t][:, c]) and np.array_equal(B[f"{s}_Z"], X[~t][:, c]); T[s] = p, y[~t], float(y[t].mean()), float(np.median(y[t])), n
    os.chdir(back); return T
def grade(d, tag, rd, out, *files):
    T = truth(d, tag, rd); R = [json.loads(l) | dict(dir=os.path.dirname(os.path.abspath(f))) for f in files if f.endswith(".jsonl") for l in open(f)]; R = [r | dict(arm=r.get("arm") or ("ours+line" if r["method"] == "ours" else r["method"])) for r in R if "arm" in r or r["method"] not in ("pysr", "pysr_big", "operon")]; R += [dict(r, arm="sissopp_bic", expr=r["expr"] and min(r["front"], key=lambda q: q["bic"])["expr"]) for r in R if r["arm"] == "sissopp"]
    H = json.load(open(f"{d}/{tag}_sha256.json")); side = {int(k[-6:-4]) for k, h in H.items() if h["side"]}; need = {s for s in T} if "--trial" not in files else {r["seed"] for r in R}; have = collections.defaultdict(list); [have[r["arm"]].append(r["seed"]) for r in R]
    for a, s in have.items(): want = {q for q in need if q // 10 in side} if a in ("bms", "sissopp", "sissopp_bic") else need; assert sorted(s) == sorted(want) or "--trial" in files and len(set(s)) == len(s), (a, "missing or double", sorted(want ^ set(s)))
    with multiprocessing.Pool(4) as P: Q = P.map(one, [(r, *T[r["seed"]][:4]) for r in R], chunksize=4)
    for s in sorted(need): v = ridge(T[s][0], s); z = T[s][1]; Q.append(dict(seed=s, arm="ridge_own", ok=bool(np.isfinite(v).all()), size=None, sq=float(((v - z) ** 2).sum()), ab=float(np.abs(v - z).sum()), status="ok", secs=0))
    L = [r["lead"] > 0 for r in R if r["arm"] == "ours+line" and r["status"] == "ok"]; print("the line leads in", sum(L), "of", len(L), "folds")
    base = {s: dict(name=n, sq=float(((z - m) ** 2).sum()), ab=float(np.abs(z - md).sum())) for s, (p, z, m, md, n) in T.items() if s in need}; json.dump(dict(rows=Q, base={str(k): v for k, v in base.items()}), open(out, "w")); print(len(Q), "rows,", len({b["name"] for b in base.values()}), "sets graded")
def table(G, m):  # -> arm -> set -> error without cap
    B = {int(k): v for k, v in G["base"].items()}; E = collections.defaultdict(lambda: collections.defaultdict(lambda: [0., 0.]))
    for q in G["rows"]: b = B[q["seed"]]; e = E[q["arm"]][b["name"]]; e[0] += q[m] if q["ok"] else b[m]; e[1] += b[m]
    return {a: {n: x / y for n, (x, y) in v.items()} for a, v in E.items()}
def report(f, marks=None):
    import posterior as PO; G = json.load(open(f)); names = sorted({b["name"] for b in G["base"].values()}); M = [l.strip() for l in open(marks) if l.strip()] if marks else names; assert set(M) <= set(names); bad = collections.Counter(q["arm"] for q in G["rows"] if not q["ok"]); size = collections.defaultdict(list); [size[q["arm"]].append(q["size"]) for q in G["rows"] if q["size"]]
    for t, S in (("measured sets" if marks else "ALL SETS, NOT SPLIT", M), *((("not marked as measured, no claim", sorted(set(names) - set(M))),) if marks else ())):
        for m, w in (("sq", "squared error (main number)"), ("ab", "absolute error (secondary, no verdict)")):
            E = table(G, m); c = lambda a, n: min(1., E[a][n]); print(f"\n## {t}: {len(S)}, {w}\n| arm | sets | mean, cap 1 | median, no cap | worse than the mean | failed folds | size | ours better by, {PO.HEAD} |\n|" + "---|" * 12)
            for a in sorted(E, key=lambda a: np.mean([c(a, n) for n in S if n in E[a]] or [9])):
                K = [n for n in S if n in E[a]]
                if not K: continue
                v = PO.show(PO.error([c(a, n) - c("ours", n) for n in K]), "error", .95) if a != "ours" and len(K) >= 5 else " | ".join("-" * 5); print(f"| {a} | {len(K)} | {np.mean([c(a, n) for n in K]):.4f} | {np.median([E[a][n] for n in K]):.4f} | {sum(E[a][n] > 1 for n in K)} | {bad[a]} | {int(np.median(size[a])) if size[a] else '-'} | {v} |")
    E = table(G, "sq"); lost = collections.defaultdict(set); [lost[q["arm"]].add(G["base"][str(q["seed"])]["name"]) for q in G["rows"] if not q["ok"]]; print("\n## Beside it, no verdict: squared error on the sets where neither the rival nor ours lost a fold\n| arm | sets | ours | it | ours better by [95%] |\n|---|---|---|---|---|")
    for a in sorted(E):
        K = [n for n in M if n in E[a] and n not in lost[a] | lost["ours"]]
        if a != "ours" and lost[a] | lost["ours"] and len(K) >= 5: u, v = (np.array([min(1., E[q][n]) for n in K]) for q in ("ours", a)); z = np.percentile(PO.error(v - u), [50, 2.5, 97.5]); print(f"| {a} | {len(K)} | {u.mean():.4f} | {v.mean():.4f} | {z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}] |")
    A = ["ours", "operon", "operon_default", "pysr_pick", "pysr_pick_big", "boom5_x", "lasso_min_x_own", "ridge_own", "tabpfn_own"]; print("\n| set | " + " | ".join(A) + " |\n|" + "---|" * (len(A) + 1)); [print(f"| {n} | " + " | ".join(f"{E[a][n]:.3f}" if n in E.get(a, {}) else "-" for a in A) + " |") for n in names]
if __name__ == "__main__": dict(grade=grade, report=report)[sys.argv[1]](*[a for a in sys.argv[2:]])
