"""Check 1. Hash (X, y, check points, noiseless f) as each runner builds them, all cases of a suite.
usage: cd BRANCH_CHECKOUT; python audit_data.py RUNNER SUITE > HASHES.json   then   python audit_data.py compare V2.json OTHER.json"""
import sys, os, json, hashlib, itertools, types, numpy as np
sys.path.insert(0, os.getcwd()); np.seterr(all="ignore")
h = lambda *A: [hashlib.sha256(np.ascontiguousarray(np.asarray(a, float)).tobytes()).hexdigest()[:16] for a in A]
def bench_stub(): sys.modules.setdefault("bench", types.SimpleNamespace(TARGETS={}))
def randkey(r): return f"{r['suite']}|{r['seed']}"
def v2(s):
    if s in ("new_forms", "fair_term"):
        import rand_like as L, new_forms as NF
        G = list(itertools.product(NF.NEW, L.BC.LVL, (0, 1, 2))) if s == "new_forms" else [(n, None, k) for n, k in itertools.product(L.BC.T, (0, 1, 2))]
        for i, (n, l, k) in enumerate(G): X, y, Xt, ft, *_ = L.cell(s, i); yield (f"{n}|{l}|{k}" if l else f"{n}|{k}"), h(X, y, Xt, ft)
    elif s == "random":
        import rand_base as B, bench_rand as BR
        for r in B.subset(): D = (BR.sim_rand if r["suite"] == "rand_rand" else BR.rand_classic)(r["seed"]); yield randkey(r), h(D["X"], D["y"], D["Xt"], D["ft"])
    else:
        import grid_v2 as V
        for c, k in V.jobs(s):
            if s == "linreg": import bench_linreg as BL; X, y, Xt, *_ = BL.sim(seed=k, **BL.REGIMES[c]); yield f"{c}|{k}", h(X, y)
            else: X, y, _, Xg, fg, _ = V.data(s, c, k); yield f"{c}|{k}", h(X, y, Xg, fg)
def ssa(s):  # grid-sisso-sindy-autofeat; check points are inside a closure: X, y only
    import grid as G
    for c, k in G.keys(s): X, y, _ = G.data(s, c, k); yield f"{c}|{k}", h(X, y)
def og(s):
    import grid_run as G
    for c, k, i in G.jobs(s): D = G.data(s, c, k, i); yield f"{c}|{k}", h(D["X"], D["y"], D["Xt"], D["ft"])
def lin(s):
    import lin_grid as G
    for c, k in G.keys(s): X, y, D = G.data(s, c, k); yield (c if s == "random" else f"{c}|{k}"), h(X, y, D["Xt"], D["ft"])[: 2 if s == "linreg" else 4]
def pysra(s):
    import grid_pysr as G, rand_base as R
    for c, k, i in G.jobs(s): D = R.like(s, i); yield f"{c}|{k}", h(D["X"], D["y"], D["Xt"], D["ft"])
def pysrb(s):
    import grid_pysr as G
    for c, k, _, load in G.jobs(s): D = load(); yield f"{c}|{k}", h(D["X"], D["y"], D["Xt"], D["ft"])
def bmsa(s):
    import bl_grid as G
    for c, k in G.keys(s): X, y, Xc, fc, *_ = G.data(s, c, k); yield f"{c}|{k}", h(X, y, Xc, fc)
def bmsb(s):
    import grid_bms as G, rand_base as R
    for (c, k), i in G.keys(s).items():
        if s == "nguyen": yield f"{c}|{k}", h(*G.nguyen_data(c, k))
        else: D = R.like("new_forms", i); yield f"{c}|{k}", h(D["X"], D["y"], D["Xt"], D["ft"])
def bmsc(s):
    import grid_bms as G
    for c, k, i in G.cases(s): D = G.data(s, c, k, i); yield f"{c}|{k}", h(D["X"], D["y"], D["Xt"], D["ft"])
if sys.argv[1] == "compare":
    A, B = (json.load(open(f)) for f in sys.argv[2:4]); K = set(A) & set(B); n = min(len(next(iter(A.values()))), len(next(iter(B.values())))); assert K, (list(A)[:2], list(B)[:2])
    bad = [k for k in K if A[k][:n] != B[k][:n]]; print(sys.argv[3], "| common", len(K), "| only v2", len(set(A) - K), "| only other", len(set(B) - K), "| arrays", n, "| different", len(bad), sorted(bad)[:4])
else: bench_stub(); print(json.dumps(dict(globals()[sys.argv[1]](sys.argv[2]))))
