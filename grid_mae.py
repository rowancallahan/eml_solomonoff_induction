"""Held-out MAE of the stored equations, methods x suites. Definitions: notes/grid_mae.md.
usage: python grid_mae.py [SUITE ...] -> results/grid_mae.jsonl (one row per run; the other suites are kept), results/grid_mae_cells.jsonl   (rerun when more grid rows arrive)
       python grid_mae.py table       -> markdown on stdout
New suite: one branch in `data`, its size in SIZE, its file in `rows`."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, zlib, itertools, collections, subprocess, multiprocessing, numpy as np, scipy.special as ss
import graph_eml as G, bench_unified as U, bench_classic as BC, bench_rand as BR, rand_base as RB, rand_like as L, rand_diag as RD, new_forms as NF
SIZE = dict(fair_term=120, new_forms=210, random=102, nguyen=36, poisson=48, linreg=60, classic=240, wide=108, autofe=21, odd=16)
FORMS = [n for n in NF.NEW if n[:3] not in ("N05", "N06", "N11", "N18", "N26")]; CELL = dict(fair_term=[(n, s) for n in BC.T for s in range(3)], new_forms=[(f"{n}|{l}", s) for n in NF.NEW for l in BC.LVL for s in range(3)], classic=[(f"{n}|{l}", s) for n, l, s in L.GRID])
sh = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout
J = lambda ref, f: [json.loads(l) for l in sh("git", "show", f"{ref}:results/{f}").splitlines() if l.strip()]

# ---------------------------------------------------------------- data: X, y, [(X in, f in), (X ex, f ex)]
def data(suite, case, seed):
    assert suite in SIZE and seed < 900_000; box = None; name, _, lvl = case.partition("|")
    if suite == "random": D = (BR.sim_rand if case == "rand_rand" else BR.rand_classic)(seed); return D["X"], D["y"], [(D["Xt"], D["ft"]), (D["Xe"], D["fe"])]
    if suite == "odd": import bench_odd as BO; D = BO.sim(case, seed); return D["X"], D["y"], [(D["Xi"], D["fi"]), (D["Xe"], D["fe"])]
    if suite in ("fair_term", "new_forms", "classic"):
        X, y, Xi, fi, _, me, _ = L.cell(suite, CELL[suite].index((case, seed))); assert (me["law"], me["seed"]) == (name, seed)
        g, box = NF.NEW[name][:2] if suite == "new_forms" else BC.T[name][1:]; f = lambda Z: g(*Z.T) + (me["b"] * Z[:, 0] if suite == "fair_term" else 0)
    if suite == "wide": import bench_wide as BW; f, box, _ = BW.T[name]; X, y, Xi, fi = BW.data(name, lvl, seed)
    if suite == "autofe": import bench_autofe as BA; f = BA.TR[case][0]; X, y, Xi, fi = BA.sim(case, 5, 1000, 10, seed)[:4]; box = [(.5, 2.5)] * 5
    if suite == "poisson": import bench_poisson as BP; p, hi, h, th = BP.T[name][:4]; f = lambda Z: h(Z, th); X, y, Xi, _, fi = BP.sim(name, int(lvl), seed); box = [(0, hi)] * p
    if suite == "linreg": import bench_linreg as BL; X, y, Xi, _, b, g = BL.sim(seed=seed, **BL.REGIMES[case]); f = lambda Z: 1 + Z @ b + (g[2] * Z[:, g[0]] * Z[:, g[1]] if g else 0); fi = f(Xi); box = [(-2, 2)] * len(b)
    if suite == "nguyen":
        import data_papers as D; X, y0, t = D.gen(case); y = y0 + .01 * np.sqrt(np.mean(y0 ** 2)) * np.random.default_rng(seed).standard_normal(len(y0)); lo, hi = (D.NG.get(int(case[6:])) or D.NG2[int(case[6:])])[1:]; box = [(lo, hi)] * X.shape[1]
        f = lambda Z: eval(t, {k: getattr(np, k) for k in ("sin", "cos", "log", "sqrt")} | {f"x{j}": z for j, z in enumerate(Z.T)}); Xi = np.random.default_rng(1).uniform(X.min(0), X.max(0), (1000, X.shape[1])); fi = f(Xi); assert np.allclose(f(X), y0)
    assert np.allclose(f(Xi), fi, rtol=1e-12)  # f is the suite's truth
    rng = np.random.default_rng([seed, zlib.crc32(f"{suite}|{case}".encode())]); lo, hi = np.array(box, float).T; n, p = 2000, len(box); Xe = rng.standard_normal((n, p)) if suite == "linreg" else rng.uniform(lo, hi, (n, p))
    def used(j): A, B = Xe[:40], Xe[:40].copy(); B[:, j] = B[::-1, j]; return np.abs(f(B) - f(A)).max() > 1e-9 * np.abs(f(A)).max()
    for j in list(filter(used, range(p))): Xe[:, j] = rng.uniform(hi[j], hi[j] + .4 * (hi[j] - lo[j]), n)  # only inputs the truth uses
    return X, y, [(Xi, fi), (Xe, f(Xe))]

# ---------------------------------------------------------------- stored rows -> suite, case, seed, method, expr, status, src, exact, cap, x0 (name of the first input), check
def rows():
    B = [b for b in sh("git", "for-each-ref", "refs/remotes/origin", "--format=%(refname:short)").split() if b.startswith("origin/grid-") or b == "origin/rand-bench-2"]; assert not any("holdout" in b for b in B); R, F = [], {}
    for b in B:
        for f in sh("git", "ls-tree", "-r", "--name-only", b, "results/").split():
            if f.startswith("results/grid_") and f.endswith(tuple(f"_{s}.jsonl" for s in SIZE)): r = J(b, f[8:]); F[f[8:]] = max(F.get(f[8:], []), r, key=len)
    def add(r, src, suite, case, seed, method, expr, exact, cap=10 ** 9, x0="x1", status="ok", **k):
        if suite in SIZE: R.append(dict(suite=suite, case=case, seed=seed, method=method, expr=expr or "", exact=bool(exact), cap=cap, x0=x0, status=status, src=src, budget=r.get("budget"), secs=r.get("secs"), **k))
    lp = {("random", r["suite"], r["seed"]): r for r in J("HEAD", "rand_102_7f6ec0d.jsonl")} | {(r["cell"], *CELL[r["cell"]][r["index"]]): r for r in J("HEAD", "rand_like.jsonl") if r["cell"] in ("fair_term", "new_forms")}
    for f, Q in F.items():
        for r in Q:
            v2 = r["method"] == "v2"; s, k = r["suite"], {}; c = r["case"].split("|")[0] if s == "random" else r["case"]; key = r.get("key") or r["expr"]
            if v2 and r["status"] == "ok": q = lp.get((s, c, r["seed"]), {}); assert not q or q["rule_key"][:300] == key[:300]; k = dict(noise=r["rule_noise"], lp=q.get("rule_lp"), maxerr=r["maxerr"] if not q else None)
            add(r, f, s, c, r["seed"], r["method"], key if v2 else r["expr"], r["exact"], 400 if v2 or not any(m in f for m in ("bms", "operon", "gplearn")) else 2000 if "bms" not in f else 10 ** 9, status=r.get("status", "ok"), **k)
    S7 = "7f6ec0d"  # the suites of the merged v2 code, used until the grid rows are complete
    for f, s, case in (("classic", "classic", lambda r: f"{r['target']}|{r['lvl']}"), ("wide", "wide", lambda r: f"{r['target']}|{r['nz']}"), ("autofe", "autofe", lambda r: r["target"]), ("odd", "odd", lambda r: r["target"])):
        for r in J(S7, f"v2_{f}.jsonl"): add(r, f"v2_{f}.jsonl", s, case(r), r["seed"], "v2", r["rule_key"], r["rule_recovered"], noise=r["rule_noise"], lp=r["rule_lp"])
    for r in J(S7, "v2_linreg.jsonl"): add(r, "v2_linreg.jsonl", "linreg", r["regime"], r["seed"], "v2", r["key"], r["recovered"], 300, noise="normal", lp=r["lp"])
    for r in J(S7, "v2_poisson.jsonl"): add(r, "v2_poisson.jsonl", "poisson", f"{r['truth']}|{r['N']}", r["seed"], "v2", r["eml_key"], r["eml_ok"], 200, noise="poisson", dev=r["eml_dev"])
    for i in range(4):
        for r in J("origin/bl-grid", f"blgrid_{i}.jsonl"):
            if r["method"] != "macro": add(r, "blgrid", r["suite"], r["case"], r["seed"], r["method"], r["expr"], r["exact"], 300, r2=r["r2"])
    for r in J("origin/rand-bench-2", "rand_base.jsonl"): s = "random" if r["suite"].startswith("rand_") else r["suite"]; c = (r["suite"], r["seed"]) if s == "random" else CELL[s][r["seed"]]; add(r, "rand_base.jsonl", s, *c, r["method"], r["expr"], r["strict"], 400)
    for b, f, x0 in (("bl-ref", "bl_ref_classic", "x1"), ("bl-ref", "bl_ref_classic_sissopp", "x1"), ("baselines", "fm_classic", "x1"), ("bl-bms", "fm_bms_classic", "x1"), ("main", "classic_gplearn", "X0"), ("main", "classic_sindy", "x0")):
        for r in J("origin/" + b, f + ".jsonl"):
            if r["method"] != "sisso": add(r, "fm_bms" if r["method"] == "bms" else f + ".jsonl", "classic", f"{r['target']}|{r['noise']}", r["seed"], r["method"], r["expr"], r["recovered"], 400 if f.startswith(("fm", "bl")) else 10 ** 9, x0, r2=r.get("r2"))
    C = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in R: C[r["suite"], r["method"]][r["src"]].setdefault((r["case"], r["seed"]), r)
    out = []
    for (s, m), src in C.items(): best = max(src, key=lambda f: (len(src[f]), f.startswith("grid_"))); assert len(src[best]) <= SIZE[s], (s, m, best); out += src[best].values()
    return out

# ---------------------------------------------------------------- score
NS = {k: getattr(np, k) for k in ("exp", "log", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh", "pi")} | dict(Abs=np.abs, E=np.e, gamma=ss.gamma, asin=np.arcsin, acos=np.arccos, atan=np.arctan, atan2=np.arctan2, zoo=np.nan, nan=np.nan, oo=np.inf, I=np.nan, __builtins__={})
def formula(e, x0, bms=False):  # BMS: its fac(z) = z! was stored as gamma(z), read as gamma(z + 1).  stored sympy string -> function; integers as floats (no integer overflow, 1/2 stays 0.5)
    code = compile(e, "expr", "eval"); return lambda X: np.broadcast_to(np.asarray(eval(code, NS | ({"gamma": lambda a: ss.gamma(a + 1)} if bms else {}) | {f"{x0[0]}{j + int(x0[1])}": z for j, z in enumerate(X.T)}), float), len(X))
def refit(r, X, y, pts):  # v2: structure -> constants; must reproduce the stored log posterior / maxerr
    m = G.Model(X, y, r["noise"]); m.Pf = X[:48]; top, T = RD.parse(r["expr"]); st = m.state(top, [(t, None) for t in T]); assert U.key(st) == r["expr"], (r["expr"], U.key(st)); d = {}
    if r.get("lp") is not None: d["d_lp"] = abs(st.lp - r["lp"]); assert d["d_lp"] < .02, (r["suite"], r["case"], r["seed"], r["expr"], st.lp, r["lp"])
    if r.get("maxerr") is not None:
        Xi, fi = pts[0]
        if r["suite"] == "odd": import bench_odd as BO; D = BO.sim(r["case"], r["seed"]); Xi, fi = D["Xg"], D["fg"]
        e = np.abs(U.pred(st, Xi) - fi).max() / np.abs(fi).max() if r["suite"] in ("nguyen", "linreg") else U.check(dict(st=st, m=m), Xi, fi, 1e-6)[1]["maxerr"]
        d["d_maxerr"] = abs(e - r["maxerr"]); assert d["d_maxerr"] < 1e-9 + .01 * r["maxerr"], (r["suite"], r["case"], r["seed"], r["expr"], e, r["maxerr"])
    if "dev" in r: import bench_poisson as BP; n, N = r["case"].split("|"); Xt, yt = BP.sim(n, int(N), r["seed"])[2:4]; d["d_dev"] = abs(BP.dev(yt, U.pred(st, Xt)) - r["dev"]); assert d["d_dev"] < 1e-3 * r["dev"], (r["case"], r["seed"], r["expr"], d, r["dev"])
    return lambda Z: U.pred(st, Z), d
def linreg_key(e, case, seed):  # a cut key of an exact linreg run: exact = exactly the true roots, so the key is known; the stored lp is asserted in refit
    import bench_linreg as BL; b, g = BL.sim(seed=seed, **BL.REGIMES[case])[4:]; T = [("x", int(j)) for j in np.flatnonzero(b)] + ([G.canon(("mul", ("x", g[0]), ("x", g[1])))] if g else [])
    full = " + ".join(map(G.show, sorted(T, key=repr))); assert full.startswith(e); return full
FAIL = ("timeout", "oom", "nonpositive", "crash")
def job(a):
    np.seterr(all="ignore"); (s, c, k), Q = a; X, y, pts = data(s, c, k); med = np.median(y); base = [np.abs(f - med).mean() for _, f in pts]; assert all(np.isfinite(f).all() for _, f in pts) and min(base) > 0; out = []
    fam = BR.sim_rand(k)["meta"]["fam"] if c == "rand_rand" else "law" if s == "random" else None
    for r in Q:
        o = {q: r[q] for q in ("suite", "case", "seed", "method", "src", "budget", "secs", "exact")} | dict(fam=fam); failed = r["status"].startswith(FAIL); cut = not failed and (len(r["expr"]) >= r["cap"] or not r["expr"])
        if cut and r["method"] == "v2" and s == "linreg" and r["exact"]: r["expr"], cut = linreg_key(r["expr"], c, k), False
        if failed or cut: out.append(o | dict(status="fail" if failed else "cut", why=r["status"][:60], in_=1., ex=1., mae_in=None, mae_ex=None)); continue
        f, d = refit(r, X, y, pts) if r["method"] == "v2" else (formula(r["expr"], r["x0"], r["method"] == "bms"), {}); M = [np.abs(f(Z) - t).mean() for Z, t in pts]; bad = [not np.isfinite(m) for m in M]
        if r.get("r2") is not None and not bad[0]: q = 1 - np.mean((f(pts[0][0]) - pts[0][1]) ** 2) / np.var(pts[0][1]); d["d_r2"] = abs(q - r["r2"]); assert d["d_r2"] < 1e-5 * max(1, abs(q)), (s, c, k, r["method"], q, r["r2"])  # the runner's own R2 of the fitted model
        out.append(o | dict(status="ok", nonfinite=[n for n, b in zip(("in", "ex"), bad) if b], in_=1. if bad[0] else M[0] / base[0], ex=1. if bad[1] else M[1] / base[1], mae_in=None if bad[0] else M[0], mae_ex=None if bad[1] else M[1]) | d)
    return out
def cells(R):
    C = collections.defaultdict(list); out = []
    for r in R:
        for s in [r["suite"]] + ([f"random:{r['fam']}"] if r["fam"] else []): C[s, r["method"]].append(r)
    for (s, m), Q in C.items():
        for col in ("in", "ex"):
            v = np.array([r["in_" if col == "in" else "ex"] for r in Q]); cut = np.array([r["status"] == "cut" for r in Q]); g = lambda v: dict(median=float(np.median(v)), capped_mean=float(np.minimum(v, 1).mean()), share_lt_01=float((v < .01).mean()), share_gt_1=float((v > 1).mean()))
            out.append(dict(suite=s, method=m, column=col, n=len(Q), n_suite=SIZE.get(s, 17), n_fail=sum(r["status"] == "fail" or col in r.get("nonfinite", []) for r in Q), n_cut=int(cut.sum()), exact=sum(r["exact"] for r in Q), src=Q[0]["src"], budget=Q[0]["budget"]) | g(v) | ({k + "_best": x for k, x in g(np.where(cut, 0, v)).items()} if cut.any() else {}))
    return out
def g(x): return "0" if x == 0 else f"{x:.0e}".replace("e-0", "e-") if x < .001 else f"{x:.3f}" if x < 10 else f"{x:.0f}" if x < 1e4 else f"{x:.0e}"
def table():
    C = [json.loads(l) for l in open("results/grid_mae_cells.jsonl")]; R = [json.loads(l) for l in open("results/grid_mae.jsonl")]; ms = sorted({c["method"] for c in C}, key=lambda m: (m != "v2", m)); S = list(dict.fromkeys(c["suite"] for c in C)); D = {(c["suite"], c["method"], c["column"]): c for c in C}
    def cell(c): return f"{g(c['median_best']) + ' to ' if c['median'] > 1.2 * c.get('median_best', c['median']) + 1e-9 else ''}{g(c['median'])} ({100 * c['share_lt_01']:.0f}/{100 * c['share_gt_1']:.0f})" + (f" n={c['n']}" if c["n"] < c["n_suite"] else "") + (f" cut {c['n_cut']}" if c["n_cut"] else "")
    def show(title, suites, f): print(f"\n**{title}**\n\n| method | " + " | ".join(s.replace("random:", "") for s in suites) + " |\n|---|" + "---|" * len(suites)); [print(f"| {m + (' (provisional)' if m == 'operon' else '')} | " + " | ".join("" if (s, m, "in") not in D else f(s, m) for s in suites) + " |") for m in ms if any((s, m, "in") in D for s in suites)]
    P = collections.defaultdict(dict)
    for r in R:
        for s in [r["suite"]] + ([f"random:{r['fam']}"] if r["fam"] else []): P[s, r["method"]][r["case"], r["seed"]] = r
    def versus(col):  # the same runs, cut equations left out: v2 better / worse (a difference below 1e-3 or 10% is a tie)
        def f(s, m):
            K = [k for k, r in P[s, m].items() if k in P[s, "v2"] and "cut" not in (r["status"], P[s, "v2"][k]["status"])]; a, b = (np.array([P[s, q][k][col] for k in K]) for q in ("v2", m)); t = np.maximum(1e-3, .1 * np.maximum(a, b)); return f"{(a < b - t).sum()}/{(a > b + t).sum()} of {len(K)}"
        return f
    for name, suites in (("suites", [s for s in S if ":" not in s]), ("random, by family (17 each)", [s for s in S if ":" in s])):
        if not suites: continue
        print(f"\n### {name}"); show("Exact recovery", suites, lambda s, m: f"{D[s, m, 'in']['exact']}/{D[s, m, 'in']['n']}"); show("In-range: median (% of runs < .01 / % > 1)", suites, lambda s, m: cell(D[s, m, "in"])); show("Extrapolation: median (% < .01 / % > 1)", suites, lambda s, m: cell(D[s, m, "ex"]))
        show("Capped mean, in-range / extrapolation; failed runs", suites, lambda s, m: f"{D[s, m, 'in']['capped_mean']:.2f} / {D[s, m, 'ex']['capped_mean']:.2f}; {D[s, m, 'in']['n_fail']}/{D[s, m, 'ex']['n_fail']}"); show("Same runs, in-range: v2 better / worse", suites, versus("in_")); show("Same runs, extrapolation: v2 better / worse", suites, versus("ex"))
    print("\nSources:", "; ".join(f"{s} {m}: {D[s, m, 'in']['src']}" + (f" {D[s, m, 'in']['budget']} s" if D[s, m, 'in']['budget'] else "") for s, m, c in D if c == "in" and ":" not in s))
if __name__ == "__main__":
    if sys.argv[1:] == ["table"]: table(); sys.exit()
    want = sys.argv[1:] or list(SIZE); assert set(want) <= set(SIZE); sh("git", "fetch", "-q", "origin"); T = collections.defaultdict(list); P = "results/grid_mae.jsonl"
    for r in rows():
        if r["suite"] in want: T[r["suite"], r["case"], r["seed"]].append(r)
    with multiprocessing.Pool(4) as pool: new = [r for o in pool.imap_unordered(job, sorted(T.items(), key=lambda t: t[0]), chunksize=4) for r in o]
    old = [r for r in map(json.loads, open(P)) if r["suite"] not in want] if os.path.exists(P) else []; R = sorted(old + new, key=lambda r: (list(SIZE).index(r["suite"]), r["method"], r["case"], r["seed"])); assert len({(r["suite"], r["method"], r["case"], r["seed"]) for r in R}) == len(R)
    enc = lambda o: o.item(); open(P, "w").write("".join(json.dumps(r, default=enc) + "\n" for r in R)); open("results/grid_mae_cells.jsonl", "w").write("".join(json.dumps(c, default=enc) + "\n" for c in cells(R))); print(len(new), "runs", collections.Counter(r["status"] for r in new))
