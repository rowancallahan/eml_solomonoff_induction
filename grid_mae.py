"""Held-out MAE of the stored equations, methods x suites. Definitions: notes/grid_mae.md.
usage: python grid_mae.py [SUITE ...] -> results/grid_mae.jsonl (one row per run; the other suites are kept), results/grid_mae_cells.jsonl   (rerun when more grid rows arrive)
       python grid_mae.py table       -> markdown on stdout
New suite: one branch in `data`, its size in SIZE, its file in `rows`."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, re, json, zlib, hashlib, itertools, collections, subprocess, multiprocessing, numpy as np, scipy.special as ss
import graph_eml as G, bench_unified as U, bench_classic as BC, bench_rand as BR, rand_base as RB, rand_like as L, rand_diag as RD, new_forms as NF
OLDS = ("classic", "wide", "autofe", "odd", "poisson", "nguyen"); SIZE = dict(fair_term=120, new_forms=210, random=102, nguyen=36, poisson=48, linreg=60, classic=240, wide=108, autofe=21, odd=16, srbench0=54, srbench1=54)
FORMS = [n for n in NF.NEW if n[:3] not in ("N05", "N06", "N11", "N18", "N26")]; CELL = dict(fair_term=[(n, s) for n in BC.T for s in range(3)], new_forms=[(f"{n}|{l}", s) for n in NF.NEW for l in BC.LVL for s in range(3)], classic=[(f"{n}|{l}", s) for n, l, s in L.GRID])
sh = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout
J = lambda ref, f: [json.loads(l) for l in sh("git", "show", f"{ref}:results/{f}").splitlines() if l.strip()]

# ---------------------------------------------------------------- data: X, y, [(X in, f in), (X ex, f ex)]
def data(suite, case, seed):
    assert suite in SIZE and seed < 900_000; box = None; name, _, lvl = case.partition("|")
    if suite == "random": D = (BR.sim_rand if case == "rand_rand" else BR.rand_classic)(seed); return D["X"], D["y"], [(D["Xt"], D["ft"]), (D["Xe"], D["fe"])]
    if suite == "odd": import bench_odd as BO; D = BO.sim(case, seed); return D["X"], D["y"], [(D["Xi"], D["fi"]), (D["Xe"], D["fe"])]
    if suite.startswith("srbench"):  # suite's test split, noise-free; extrapolation: same rule on the range of the sampled inputs, points where the truth is not finite are left out
        import srbench as S; X, y, Xi, _, fi, truth, syms = S.load(case, {"srbench0": 0, "srbench1": .01}[suite], seed); g = S.sp.lambdify(syms, truth, "numpy"); f = lambda Z: np.broadcast_to(np.asarray(g(*Z.T), float), len(Z)); A = np.r_[X, Xi]; box = np.c_[A.min(0), A.max(0)]
        assert np.abs(f(Xi) - fi).max() < 1e-2 * np.abs(fi).max(); fi = f(Xi)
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
    fe = f(Xe); k = np.isfinite(fe); assert k.all() or suite.startswith('srbench'), (suite, case); return X, y, [(Xi, fi), (Xe[k], fe[k]) if k.sum() >= 200 else None]

# ---------------------------------------------------------------- stored rows -> suite, case, seed, method, expr, status, src, exact, cap, x0 (name of the first input), check
OWN = dict(v2new=["origin/additive-regress"], combined=["origin/search-additive", "origin/noise", "origin/additive-regress"], final1=[], final1_ic=[])  # later versions of our method: files grid_NAME_SUITE.jsonl of these branches, constants stored
OLD = dict(pysr="pysr_old", operon="operon_old")
import srbench as SB; SUB = set(SB.SUBSET); assert len(SUB) == 54
def final1(ref="origin/search-additive"):  # one row per run and reported equation: final1 = `eq` (our column), final1_ic = `eq_ic` (after the intercept test). The breadth rows (seeds >= 900,000) are dropped as text, before parsing
    seen = set()
    for f in sh("git", "ls-tree", "-r", "--name-only", ref, "results/").split():
        for l in sh("git", "show", f"{ref}:{f}").splitlines() if f.startswith("results/grid_final1_all_") else ():
            if '"suite": "breadth"' in l: continue
            r = json.loads(l); i = r["suite"], r["case"], r["seed"]; assert r["seed"] < 900_000 and i not in seen and r["code"] == "6aac3e1"; seen.add(i)
            if "fits" in r: r["secs"] = round(sum(q["secs_raw"] for q in r["fits"].values()) / r["host_factor"], 1)  # the driver's secs can include the side test eq_ic
            for n, m in (("eq", "final1"), ("eq_ic", "final1_ic")): q = {k[len(n) + 1:]: v for k, v in r.items() if k.startswith(n + ".")}; yield {k: r.get(k) for k in ("suite", "case", "seed", "status", "secs", "secs_raw", "budget", "rule_noise", "code", "host_factor")} | dict(exact=False) | q | dict(method=m, expr=r.get(n) or "", constants=q.get("v"))
def rows():
    B = [b for b in sh("git", "for-each-ref", "refs/remotes/origin", "--format=%(refname:short)").split() if b.startswith("origin/grid-") or b in ("origin/rand-bench-2", "origin/bl-grid", *sum(OWN.values(), []))]; assert not any("holdout" in b for b in B); R, F = [], {}
    for b in B:
        for f in sh("git", "ls-tree", "-r", "--name-only", b, "results/").split():
            if f.startswith("results/grid_") and f.endswith(tuple(f"_{s}{t}.jsonl" for s in SIZE for t in ("", "_raw120", "_mdl1", "_3dec", "_bic", "_nofront", "120"))) and not f.startswith(("results/grid_cand", "results/grid_v2pair")) and (b in next((OWN[m] for m in OWN if m in f), [])) == (b in sum(OWN.values(), []) or any(m in f for m in OWN)): r = J(b, f[8:]); F.setdefault(f[8:], []).append((int(sh("git", "log", "-1", "--format=%ct", b, "--", f)), len(r), b, r))
    def add(r, src, suite, case, seed, method, expr, exact, cap=10 ** 9, x0="x1", status="ok", **k):
        if expr == "front": k |= dict(sd1={q: r[q] for q in ("exact_sd1", "exact_mdl1", "solved_mdl1", "expr_sd1", "model_mdl1") if q in r})  # what the runner stored about Operon's own pick
        if suite in SIZE: R.append(dict(suite=suite, case=case, seed=seed, method=method, expr=expr or "", exact=None if exact is None else bool(exact), cap=cap, x0=x0, status=status, src=src, budget=r.get("budget"), secs=r.get("secs"), md5=hashlib.md5((k.pop("raw", None) or r.get("expr") or r.get("model") or "").encode()).hexdigest()[:12], **k))
    lp = {("random", r["suite"], r["seed"]): r for r in J("HEAD", "rand_102_7f6ec0d.jsonl")} | {(r["cell"], *CELL[r["cell"]][r["index"]]): r for r in J("HEAD", "rand_like.jsonl") if r["cell"] in ("fair_term", "new_forms")}
    for f, v in F.items(): assert not f.startswith(("grid_sindy_", "grid_autofeat_")) or not any(len(r["expr"] or "") == 400 for r in max(v, key=lambda t: t[:2])[3]), f  # stored in full, none cut at 400 characters
    for f, (_, _, b, Q) in ((f, max(v, key=lambda t: t[:2])) for f, v in sorted(F.items(), key=lambda t: "_nofront" not in t[0])):  # copies on several branches: the latest commit. _nofront = first pass, read first so that reruns replace it
        for r in Q:
            if "target" in r and "case" not in r: r |= dict(case=f"{r['target']}|{r['noise']}", exact=r["recovered"])  # classic gplearn on bl-grid
            if "problem" in r and r["method"] == "combined": r |= dict(suite={0.: "srbench0", .01: "srbench1"}[r["noise"]], case=r["problem"], expr=r["equation"], exact=bool(r["solved"]))  # SRBench rows of the combined version; exact = SRBench's own check, constants from `constants`
            if r["method"] == "operon" and r.get("criterion") == "mdl_at_front_sd" and "expr" not in r:  # equations only in the front, each with its verdict; exact is that of the MDL pick
                q = min((m for m in r["front"] if m["bic"] is not None), key=lambda m: m["bic"]); add(r, f, r["suite"], r["case"], r["seed"], "operon", "front", None, front=r["front"], raw="", default=None, want=bool(r["exact"])); add(r, f, r["suite"], r["case"], r["seed"], "operon_bic", re.sub(r"\bX(\d+)", r"x\1", q["expr"].replace("^", "**")), q["exact"], raw=q["expr"]); continue
            if "regime" in r: r |= dict(suite="linreg", case=r["regime"], expr=r.get("expr") or "", exact=r["status"] == "ok" and r["tp"] == r["k"] and r["fp"] == 0 and r["n_other_terms"] == 0 and r["interaction"] is not False, fac_fixed=True)  # BMS linreg on bl-grid; exact = exactly the true roots
            v2 = r["method"] in ("v2", *OWN); s, k = r["suite"], {}; c = r["case"].split("|")[0] if s == "random" else r["case"]; key = r.get("key", r["expr"])  # an empty key is the constant model
            if r["method"] in OWN and r["status"] == "ok": k = dict(noise=r["rule_noise"], maxerr=r.get("maxerr"), v=r["constants"], own=(r["mae_in"], r.get("mae_ex")) if "mae_in" in r else None, r2=r.get("r2_clean"))
            elif v2 and r["status"] == "ok": q = lp.get((s, c, r["seed"]), {}); assert not q or q["rule_key"][:300] == key[:300]; k = dict(noise=r["rule_noise"], lp=q.get("rule_lp"), maxerr=r["maxerr"] if not q else None)
            m = r["method"]
            if m == "pysr" and s in OLDS and "trig" not in b: m = "pysr_old"  # reruns with sin / cos: grid-trig-pysr-a / -b only
            if f.endswith(("_3dec.jsonl", "_bic.jsonl")): assert m in ("gplearn", "sissopp"), (f, m); m += "_old"  # rows replaced by reruns in progress
            if m == "bms": k = dict(shift=not (r.get("fac_fixed") or f.startswith("grid_bms_random") and c == "rand_rand" and r["seed"] in (23, 31, 128, 163)))  # those rows already store gamma(z + 1)
            f = f.replace("_nofront", "")  # the same runs, split over two files
            if m in ("pysr", "pysr_poisson") and r.get("front"): add(r, f, s, c, r["seed"], m + "_pick", "pick", None, front=r["front"], default=(r["expr"], r["exact"]))  # second pick on the same fit: pysr_pick.py
            if "bic_pick" in r: r = r | dict(expr_bic=r["bic_pick"]["expr"], exact_bic=r["bic_pick"]["exact"])  # wide
            if m == "operon" and "front" in r and "pick_mdl" not in r and "expr_bic" not in r: assert r.get("criterion", r.get("select")) in ("bayesian_information_criterion", "bic"), (f, r.get("criterion"))  # expr is the BIC pick
            if m == "operon" and "pick_mdl" in r: add(r, f, s, c, r["seed"], "operon", "front", None, front=r["front"], raw="", default=(None, r["exact"]), idx=(r["pick_mdl"], r["pick_len"]), exact_len=r["exact_len"], dropped=r["dropped"]); m = "operon_bic"; r = r | dict(exact=r["exact_bic"])  # expr = the BIC pick
            elif m == "operon" and "front" in r:  # one stored front -> operon, operon_length (operon_pick); expr = the BIC pick, in newer files the MDL pick with the BIC pick beside it
                add(r, f, s, c, r["seed"], "operon", "front", None, front=r["front"], raw="", default=(r["expr"], r["exact"]) if "expr_bic" in r else None); m = "operon_bic"
                if "expr_bic" in r: r = r | dict(expr=r["expr_bic"], exact=r["exact_bic"])
            elif m == "operon": m = "operon_old"  # no front: old selection rule
            add(r, f, s, c, r["seed"], m, key if v2 else re.sub(r"\bX(\d+)", r"x\1", r["expr"].replace("^", "**")) if m == "operon_bic" else r["expr"], r["exact"], 10 ** 9 if f.startswith(("grid_sindy_", "grid_autofeat_")) or f in ("grid_boom_linreg.jsonl", "grid_susier_linreg.jsonl", "grid_lasso_linreg.jsonl") else 400 if v2 or not any(m in f for m in ("bms", "operon", "gplearn")) else 2000 if "bms" not in f else 10 ** 9, status=r.get("status", "ok"), x0="cols" if f.startswith(("grid_pysr_srbench", "grid_gplearn_srbench")) else "x1", **k)  # those rows: gplearn and the default PySR pick in the problem's own names, front in x1..
    for i in range(4):
        for r in J("origin/bl-grid", f"blgrid_{i}.jsonl"):
            if r["method"] != "macro": add(r, "blgrid", r["suite"], r["case"], r["seed"], OLD.get(r["method"], r["method"]), r["expr"], r["exact"], 300, r2=r["r2"])
    for r in J("origin/rand-bench-2", "rand_base.jsonl"): s = "random" if r["suite"].startswith("rand_") else r["suite"]; c = (r["suite"], r["seed"]) if s == "random" else CELL[s][r["seed"]]; add(r, "rand_base.jsonl", s, *c, "operon_old" if r["method"] == "operon" else "pysr_old" if r["method"] == "pysr" and s in OLDS else r["method"], r["expr"], r["strict"], 400)
    for b, f, x0 in (("bl-ref", "bl_ref_classic", "x1"), ("bl-ref", "bl_ref_classic_sissopp", "x1"), ("baselines", "fm_classic", "x1"), ("bl-bms", "fm_bms_classic", "x1"), ("main", "classic_gplearn", "X0"), ("main", "classic_sindy", "x0")):
        for r in J("origin/" + b, f + ".jsonl"):
            if r["method"] != "sisso": add(r, "fm_bms" if r["method"] == "bms" else f + ".jsonl", "classic", f"{r['target']}|{r['noise']}", r["seed"], OLD.get(r["method"], r["method"]), r["expr"], r["recovered"], 400 if f.startswith(("fm", "bl")) else 10 ** 9, x0, r2=r.get("r2"))
    done = {r["problem"] for f in ("srb_run600", "srb_run601") for r in J("origin/srbench", f + ".jsonl") if r["method"] == "v2b"}  # clean v2 at 600 s: these, plus the runs solved at 120 s
    for f in ("srb_run", "srb_run600", "srb_run601", "srb_pysr600", "srb_pysr600_n001", "srb_bms600_n001"):
        for r in J("origin/srbench", f + ".jsonl"):
            if r["method"] == "v2b" and r["noise"] == 0 and r["seed"] == 0 and r["problem"] in SUB and (f != "srb_run" or r["problem"] not in done and r["solved"]): add(r, "srb v2 600 s", "srbench0", r["problem"], 0, "v2_fbadc8b", r.get("model"), bool(r["solved"]), x0="cols", status="timeout" if "error" in r else "ok", r2=r.get("r2_clean"))
            m = {"v2b": "v2", "operon": "operon_old"}.get(r["method"], r["method"])
            if r["method"] not in ("v2", "macro") and r["seed"] == 0 and r["problem"] in SUB: add(r, f"{f} {r['budget']:.0f} s", {0.: "srbench0", .01: "srbench1"}[r["noise"]], r["problem"], 0, "v2_fbadc8b" if m == "v2" else m, r.get("model"), bool(r["solved"]), x0="cols", status="timeout" if "error" in r else "ok", r2=r.get("r2_clean"))
    for r in J("origin/grid-trig-operon", "grid_operon_srbench.jsonl"):  # fair pick from the front; the runner's own pick (MDL at sd 1, `model`) only lends its exactness where both picks agree
        add(r, "grid_operon_srbench.jsonl", {0.: "srbench0", .01: "srbench1"}[r["noise"]], r["problem"], r["seed"], "operon", "front", None, front=[m | dict(exact=bool(r["solved"])) if m["expr"] == r["model"] else m for m in r["front"]], default=None, raw="")
    for r in J("bb53a96", "srb_bms120ref.jsonl"): add(r, "grid_bms_srb120ref.jsonl", {0.: "srbench0", .01: "srbench1"}[r["noise"]], r["problem"], r["seed"], "bms", r["model"], bool(r["solved"]), x0="cols", shift=False, r2=r["r2_clean"])  # branch grid-bms-a, 120 reference s; gamma(z + 1) as stored
    for r in final1():
        if r["suite"] in ("real", "core", "bigp"): continue
        s, c = r["suite"], r["case"]; ok = r["status"] == "ok"
        if s == "srbench": c, z = c.split("@"); s = {0.: "srbench0", .01: "srbench1"}[float(z)]
        add(r, "grid_final1_all", s, c.split("|")[0] if s == "random" else c, r["seed"], r["method"], r["key"] if ok else "", r["exact"], status=r["status"], **(dict(noise=r["rule_noise"], v=r["constants"], own=(r["mae_in"], r.get("mae_ex"), r["mse_in"], r.get("mse_ex"))) if ok else {}))
    C = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in R: C[r["suite"], r["method"]][r["src"]][r["case"], r["seed"]] = r  # reruns are appended to the same file: the last row wins
    out = []
    for (s, m), src in C.items(): best = max(src, key=lambda f: (len(src[f]), f.startswith("grid_"), "120.jsonl" in f and "raw" not in f, "v2 600 s" in f, "120 s" in f)); assert len(src[best]) <= SIZE[s], (s, m, best); out += src[best].values()
    return out

# ---------------------------------------------------------------- score
NS = {k: getattr(np, k) for k in ("exp", "log", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh", "pi")} | dict(Abs=np.abs, E=np.e, gamma=ss.gamma, asin=np.arcsin, acos=np.arccos, atan=np.arctan, atan2=np.arctan2, re=np.real, im=np.imag, square=np.square, sign=np.sign, zoo=np.nan, nan=np.nan, oo=np.inf, I=np.nan, __builtins__={})
def formula(e, x0, shift=False, cols=None):  # BMS: its fac(z) = z! was stored as gamma(z), read as gamma(z + 1).  stored sympy string -> function; integers as floats (no integer overflow, 1/2 stays 0.5)
    code = compile(e, "expr", "eval"); return lambda X: np.broadcast_to(np.asarray(eval(code, NS | ({"gamma": lambda a: ss.gamma(a + 1)} if shift else {}) | {cols[j] if x0 == "cols" else f"{x0[0]}{j + int(x0[1])}": z for j, z in enumerate(X.T)}), float), len(X))
def refit(r, X, y, pts):  # v2new: constants are stored and set, not refitted. v2: structure -> constants; must reproduce the stored log posterior / maxerr
    m = G.Model(X, y, r["noise"]); m.Pf = X[:48]; top, T = RD.parse(r["expr"]); st = m.state(top, [(t, None) for t in T]); assert U.key(st) == r["expr"], (r["expr"], U.key(st)); d = {}
    if "v" in r: assert st.v is None or len(st.v) == len(r["v"]); st.v = np.array(r["v"])  # None: no fit found here from the fixed starts; the stored constants are used and must give the runner's errors (d_own)
    if r.get("lp") is not None: d["d_lp"] = abs(st.lp - r["lp"]); assert d["d_lp"] < .02, (r["suite"], r["case"], r["seed"], r["expr"], st.lp, r["lp"])
    if r.get("maxerr") is not None:
        Xi, fi = pts[0]
        if r["suite"] == "odd": import bench_odd as BO; D = BO.sim(r["case"], r["seed"]); Xi, fi = D["Xg"], D["fg"]
        e = np.abs(U.pred(st, Xi) - fi).max() / np.abs(fi).max() if r["suite"] in ("nguyen", "linreg") else U.check(dict(st=st, m=m), Xi, fi, 1e-6)[1]["maxerr"]
        d["d_maxerr"] = abs(e - r["maxerr"]); assert d["d_maxerr"] < 1e-9 + .01 * r["maxerr"], (r["suite"], r["case"], r["seed"], r["expr"], e, r["maxerr"])
    return lambda Z: U.pred(st, Z), d
def linreg_key(e, case, seed):  # a cut key of an exact linreg run: exact = exactly the true roots, so the key is known; the stored lp is asserted in refit
    import bench_linreg as BL; b, g = BL.sim(seed=seed, **BL.REGIMES[case])[4:]; T = [("x", int(j)) for j in np.flatnonzero(b)] + ([G.canon(("mul", ("x", g[0]), ("x", g[1])))] if g else [])
    full = " + ".join(map(G.show, sorted(T, key=repr))); assert full.startswith(e); return full
FAIL = ("timeout", "oom", "nonpositive", "crash")
def job(a):
    np.seterr(all="ignore"); (s, c, k), Q = a; X, y, pts = data(s, c, k); med = np.median(y); pts = [p for p in pts if p is not None]; base = [np.abs(f - med).mean() for _, f in pts]; assert all(np.isfinite(f).all() for _, f in pts) and min(base) > 0; out = []; cols = [str(v) for v in SB.load(c, 0, k)[6]] if s.startswith("srbench") else None
    fam = BR.sim_rand(k)["meta"]["fam"] if c == "rand_rand" else "law" if s == "random" else None
    for r in list(Q):  # Operon fronts: the fixed rule of operon_pick on this fit's training data
        if r["expr"] == "front":
            import operon_pick as OP
            if r.get("dropped"):  # as the runner (grid_pick.py on bl-grid): members whose printed constants no longer give the fitted model
                import pyoperon as op; ds, Pr, names = OP.problem(X, y); ok = lambda m: abs(np.mean((np.asarray(op.Evaluate(op.DispatchTable(), OP.parse(m["expr"], names), ds, Pr.TrainingRange), float) - y) ** 2) - m["mse"]) < 1e-3 * m["mse"] + 1e-9 * y.var(); F = [m for m in r["front"] if ok(m)]; assert len(F) == len(r["front"]) - r["dropped"]; r["front"] = F
            P = OP.pick(X, y, r["front"]); assert not r["default"] or (P["mdl"], P["length"]) == r["idx"] if "idx" in r else not r["default"] or r["front"][P["mdl"]]["expr"] == r["default"][0], (s, c, k, P["mdl"], P["length"], r.get("idx")); assert "want" not in r or bool(r["front"][P["mdl"]]["exact"]) == r["want"], (s, c, k, P["mdl"]); Q.remove(r); Q += [r | dict(method=m, expr=r["front"][P[q]]["expr"].replace("^", "**").replace("X", "x"), exact=r["default"][1] if q == "mdl" and r["default"] else r.get("exact_len", r["front"][P[q]].get("exact")), md5=hashlib.md5(r["front"][P[q]]["expr"].encode()).hexdigest()[:12]) for m, q in (("operon", "mdl"), ("operon_length", "length"))]
            d = min(range(len(r["front"])), key=lambda i: v if (v := r["front"][i]["mdl"]) is not None and np.isfinite(v) else np.inf); m = r["front"][d]; z = r["sd1"]; e = [bool(z[q]) for q in ("exact_sd1", "exact_mdl1", "solved_mdl1") if q in z]; w = [z[q] for q in ("expr_sd1", "model_mdl1") if q in z]; assert not w or w[0] == m["expr"], (s, c, k, d)  # Operon's own default: smallest stored MDL (noise sd 1)
            Q.append(r | dict(method="operon_default", expr=m["expr"].replace("^", "**").replace("X", "x"), exact=e[0] if e else m["exact"] if "exact" in m else next((q["exact"] for q in Q if q["method"] == "operon" and d == P["mdl"]), None), md5=hashlib.md5(m["expr"].encode()).hexdigest()[:12]))
        if r["expr"] == "pick": import pysr_pick as PP; e = r["front"][PP.pick(X, y, r["front"], "poisson" in r["method"])]["expr"]; r |= dict(expr=e, exact=bool(r["default"][1]) if e == r["default"][0] else None, md5=hashlib.md5(e.encode()).hexdigest()[:12])
    for r in Q:
        o = {q: r[q] for q in ("suite", "case", "seed", "method", "src", "budget", "secs", "exact", "md5")} | dict(fam=fam); failed = r["status"].startswith(FAIL); cut = not failed and (len(r["expr"]) >= r["cap"] or not r["expr"] and r["method"] not in ("v2", *OWN))
        if cut and r["method"] == "v2" and s == "linreg" and r["exact"]: r["expr"], cut = linreg_key(r["expr"], c, k), False
        if failed or cut: out.append(o | dict(status="fail" if failed else "cut", why=r["status"][:60], in_=1., ex=1. if len(pts) > 1 else None, mae_in=None, mae_ex=None, mse_in=1., mse_ex=1. if len(pts) > 1 else None)); continue
        f, d = refit(r, X, y, pts) if r["method"] in ("v2", *OWN) else (formula(r["expr"], r["x0"], r["method"] == "bms" and r.get("shift", True), cols), {}); M = [np.abs(f(Z) - t).mean() for Z, t in pts]; S = [((f(Z) - t) ** 2).mean() / ((med - t) ** 2).mean() for Z, t in pts]; S = [v if np.isfinite(v) else 1. for v in S] + [None] * (2 - len(S)); two = len(M) > 1; M += [np.nan] * (2 - len(M)); base = (base * 2)[:2]; bad = [not np.isfinite(m) for m in M]
        if r.get("r2") is not None and not bad[0]: q = 1 - np.mean((f(pts[0][0]) - pts[0][1]) ** 2) / np.var(pts[0][1]); d["d_r2"] = abs(q - r["r2"]); assert s.startswith("srbench") or d["d_r2"] < 1e-5 * max(1, abs(q)), (s, c, k, r["method"], q, r["r2"])  # the runner's own R2 of the fitted model
        if r.get("own"): d["d_own"] = max(abs(a - b) / max(b, 1e-6) for a, b in zip([m / q for m, q in zip(M, base)], r["own"]) if b and np.isfinite(a)); assert d["d_own"] < 1e-6, (s, c, k, M, base, r["own"])  # the runner's own errors
        out.append(o | dict(status="ok", nonfinite=[n for n, b in zip(("in", "ex"), bad) if b and (n == "in" or two)], in_=1. if bad[0] else M[0] / base[0], ex=None if not two else 1. if bad[1] else M[1] / base[1], mse_in=S[0], mse_ex=S[1], mae_in=None if bad[0] else M[0], mae_ex=None if bad[1] else M[1]) | d)
    return out
def tabpfn(want):  # tabpfn_sim.py: predictions scored there on the same points, no equation
    return [{k: v for k, v in r.items() if k in ("suite", "case", "seed", "method", "budget", "secs", "in_", "ex", "mae_in", "mae_ex", "mse_in", "mse_ex")} | dict(src="tabpfn_sim.jsonl", exact=None, status="ok" if r["status"] == "ok" else "fail", why=r["status"], fam=BR.sim_rand(r["seed"])["meta"]["fam"] if r["case"] == "rand_rand" else "law" if r["suite"] == "random" else None) for r in map(json.loads, open("results/tabpfn_sim.jsonl")) if r["suite"] in want]
def late(R): return [r | dict(method="v2_120", exact=False, status="fail", in_=1., mse_in=1., ex=None if r["ex"] is None else 1., mse_ex=None if r["ex"] is None else 1.) if r["secs"] > 120 else r | dict(method="v2_120") for r in R if r["method"] == "v2"]  # v2 at the 120 s of the others
def over(r):  # declared rule for our own rows: true time > 121 reference s = error 1. The real errors stay in `late_errors` (footnote of the tables)
    E = ("in_", "ex", "mse_in", "mse_ex"); return r if r["method"] not in OWN or r["status"] != "ok" or r["secs"] <= 121 else r | dict(status="fail", why=f"late {r['secs']} s", exact=False, late_errors={k: r[k] for k in E}) | {k: None if r[k] is None else 1. for k in E}
def cells(R):
    C = collections.defaultdict(list); out = []
    for r in R + late(R):
        for s in [r["suite"]] + ([f"random:{r['fam']}"] if r["fam"] else []): C[s, r["method"]].append(r)
    for (s, m), Q0 in C.items():
        for col in ("in", "ex"):
            Q = [r for r in Q0 if r["in_" if col == "in" else "ex"] is not None]
            v = np.array([r["in_" if col == "in" else "ex"] for r in Q]); cut = np.array([r["status"] == "cut" for r in Q]); w = np.array([r["mse_" + col] for r in Q]); g = lambda v, p="": {p + "median": float(np.median(v)), p + "capped_mean": float(np.minimum(v, 1).mean()), p + "share_lt_01": float((v < .01).mean()), p + "share_gt_1": float((v > 1).mean())}
            out.append(dict(suite=s, method=m, column=col, n=len(Q), n_suite=SIZE.get(s, 17), n_fail=sum(r["status"] == "fail" or col in r.get("nonfinite", []) for r in Q), n_cut=int(cut.sum()), exact=None if any(r["exact"] is None for r in Q) else sum(r["exact"] for r in Q), src=Q[0]["src"], budget=Q[0]["budget"]) | g(v) | g(w, "mse_") | ({k + "_best": x for k, x in (g(np.where(cut, 0, v)) | g(np.where(cut, 0, w), "mse_")).items()} if cut.any() else {}))
    return out
def g(x): return "0" if x == 0 else f"{x:.0e}".replace("e-0", "e-") if x < .001 else f"{x:.3f}" if x < 10 else f"{x:.0f}" if x < 1e4 else f"{x:.0e}"
def table():
    C = [json.loads(l) for l in open("results/grid_mae_cells.jsonl")]; R = [json.loads(l) for l in open("results/grid_mae.jsonl")]; ms = sorted({c["method"] for c in C}, key=lambda m: (m != "final1", m != "final1_ic", m != "combined", not m.startswith("v2"), m)); S = list(dict.fromkeys(c["suite"] for c in C)); D = {(c["suite"], c["method"], c["column"]): c for c in C}
    def cell(c): return f"{g(c['median_best']) + ' to ' if c['median'] > 1.2 * c.get('median_best', c['median']) + 1e-9 else ''}{g(c['median'])} ({100 * c['share_lt_01']:.0f}/{100 * c['share_gt_1']:.0f})" + (f" n={c['n']}" if c["n"] < c["n_suite"] else "") + (f" cut {c['n_cut']}" if c["n_cut"] else "")
    def show(title, suites, f): print(f"\n**{title}**\n\n| method | " + " | ".join(s.replace("random:", "") for s in suites) + " |\n|---|" + "---|" * len(suites)); [print(f"| {m} | " + " | ".join("" if (s, m, "in") not in D else f(s, m) for s in suites) + " |") for m in ms if any((s, m, "in") in D for s in suites)]
    P = collections.defaultdict(dict)
    for r in R + late(R):
        for s in [r["suite"]] + ([f"random:{r['fam']}"] if r["fam"] else []): P[s, r["method"]][r["case"], r["seed"]] = r
    def versus(col):  # the same runs, cut equations left out: v2 better / worse (a difference below 1e-3 or 10% is a tie)
        def f(s, m):
            K = [k for k, r in P[s, m].items() if k in P[s, "v2"] and r[col] is not None and "cut" not in (r["status"], P[s, "v2"][k]["status"])]; a, b = (np.array([P[s, q][k][col] for k in K]) for q in ("v2", m)); t = np.maximum(1e-3, .1 * np.maximum(a, b)); return f"{(a < b - t).sum()}/{(a > b + t).sum()} of {len(K)}"
        return f
    for name, suites in (("suites", [s for s in S if ":" not in s]), ("random, by family (17 each)", [s for s in S if ":" in s])):
        if not suites: continue
        print(f"\n### {name}"); show("Exact recovery", suites, lambda s, m: "?" if D[s, m, 'in']['exact'] is None else f"{D[s, m, 'in']['exact']}/{D[s, m, 'in']['n']}"); show("In-range: median (% of runs < .01 / % > 1)", suites, lambda s, m: cell(D[s, m, "in"])); show("Extrapolation: median (% < .01 / % > 1)", suites, lambda s, m: cell(D[s, m, "ex"]))
        show("Mean squared error / that of the median, in-range median / extrapolation median (capped means)", suites, lambda s, m: f"{g(D[s, m, 'in']['mse_median'])} / {g(D[s, m, 'ex']['mse_median'])} ({D[s, m, 'in']['mse_capped_mean']:.2f} / {D[s, m, 'ex']['mse_capped_mean']:.2f})")
        show("Capped mean, in-range / extrapolation; failed runs", suites, lambda s, m: f"{D[s, m, 'in']['capped_mean']:.2f} / {D[s, m, 'ex']['capped_mean']:.2f}; {D[s, m, 'in']['n_fail']}/{D[s, m, 'ex']['n_fail']}"); show("Same runs, in-range: v2 better / worse", suites, versus("in_")); show("Same runs, extrapolation: v2 better / worse", suites, versus("ex"))
    print("\nLate rows of our method, counted as error 1 (true time > 121 s); real errors MAE in / ex, MSE in / ex:", "; ".join(f"{r['method']} {r['suite']} {r['case']} seed {r['seed']}, {r['secs']} s: " + " / ".join("-" if v is None else g(v) for v in r["late_errors"].values()) for r in R if "late_errors" in r) or "none")
    print("\nSources:", "; ".join(f"{s} {m}: {D[s, m, 'in']['src']}" + (f" {D[s, m, 'in']['budget']} s" if D[s, m, 'in']['budget'] else "") for s, m, c in D if c == "in" and ":" not in s))
if __name__ == "__main__":
    if sys.argv[1:] == ["table"]: table(); sys.exit()
    want = sys.argv[1:] or list(SIZE); assert set(want) <= set(SIZE); sh("git", "fetch", "-q", "origin"); T = collections.defaultdict(list); P = "results/grid_mae.jsonl"
    for r in rows():
        if r["suite"] in want: T[r["suite"], r["case"], r["seed"]].append(r)
    with multiprocessing.Pool(int(os.environ.get("NPROC", 4))) as pool: new = [r for o in pool.imap_unordered(job, sorted(T.items(), key=lambda t: t[0]), chunksize=4) for r in map(over, o)] + tabpfn(want)
    old = [r for r in map(json.loads, open(P)) if r["suite"] not in want] if os.path.exists(P) else []; R = sorted(old + new, key=lambda r: (list(SIZE).index(r["suite"]), r["method"], r["case"], r["seed"])); assert len({(r["suite"], r["method"], r["case"], r["seed"]) for r in R}) == len(R)
    enc = lambda o: o.item(); open(P, "w").write("".join(json.dumps(r, default=enc) + "\n" for r in R)); open("results/grid_mae_cells.jsonl", "w").write("".join(json.dumps(c, default=enc) + "\n" for c in cells(R))); print(len(new), "runs", collections.Counter(r["status"] for r in new))
