"""Checks 2b + 3. One common rule for every stored formula of every package (v2's rule, bench_unified.check): all floats free, plus an intercept and one scale per additive term; refit to the noiseless f;
max rel. error < tol; no additive term ~0; no float without effect. Prints the rows whose stored verdict disagrees. usage: cd grid-linear checkout; python audit_common.py WT_DIR SHARD/N > out.jsonl; python audit_common.py report out*.jsonl"""
import sys, os, types, json, glob, itertools, collections; sys.path.insert(0, os.getcwd()); sys.modules["bench"] = types.SimpleNamespace(TARGETS={})
import numpy as np, sympy as sp
from scipy.optimize import least_squares
def common(e, xs, Xc, fc, tol, starts=3, sub=400):  # -> verdict: exact | junk (matches, but with dead constants / terms) | no ; max rel. error
    e = sp.Add(*[(t.as_coeff_Mul()[1] if t.free_symbols else t) for t in sp.Add.make_args(e)], evaluate=False) if len(sp.Add.make_args(e)) > 1 else e.as_coeff_Mul()[1]  # leading coefficients = the free scales
    fl = sorted(e.atoms(sp.Float), key=float); cs = sp.symbols(f"k0:{len(fl)}"); e = e.xreplace(dict(zip(fl, cs))); T = [t for t in sp.Add.make_args(e) if t.has(*xs)]; m = len(T)
    if not m or m + len(fl) > 40: return "skip", None
    used = [c for c in cs if any(t.has(c) for t in T)]; z0 = np.array([float(f) for f, c in zip(fl, cs) if c in used]); g = sp.lambdify([used, xs], T, ["numpy", "scipy"]); s = np.abs(fc).max(); n = len(used); best = None
    F = lambda th: np.array([np.broadcast_to(np.asarray(v, dtype=float), fc.shape) for v in g(list(th), list(Xc.T))])
    if not np.isfinite(F(z0)).all(): return "nonfinite", None
    def proj(th):  # scales and intercept in closed form (variable projection)
        A = np.c_[np.ones(len(fc)), F(th).T]; A = np.clip(np.nan_to_num(A, nan=1e6, posinf=1e12, neginf=-1e12), -1e12, 1e12); w = np.abs(A).max(0) + 1e-300; b = np.linalg.lstsq(A / w, fc, rcond=1e-14)[0] / w; return A, b, np.nan_to_num((A @ b - fc) / s, nan=1e3, posinf=1e3, neginf=-1e3)
    if (e0 := float(np.abs(proj(z0)[2]).max())) > .3: return "no", e0  # the fitted formula, best scales, is > 30% off somewhere: not the truth with noisy constants
    if n and len(fc) > sub:  # constants refit on 400 points (speed), verdict on all points
        v = common_theta(g, z0, Xc[:sub], fc[:sub]); z0 = v if np.abs(proj(v)[2]).max() < e0 else z0
    for k in range(starts if n else 1):
        th = z0 * (1 + .1 * np.random.default_rng(k).standard_normal(n) * (k > 0))
        if n:
            th = least_squares(lambda t: proj(t)[2], th, method="trf", x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=25).x
        A, b, r = proj(th); err = np.abs(r).max()
        if best is None or err < best[0]: best = (err, th, A, b)
        if err < tol or best[0] > 1e-3: break  # extra starts only when the first refit is close
    err, th, A, b = best
    if not err < tol: return "no", float(err)
    sz = np.abs(b[1:]) * A[:, 1:].std(0) / fc.std(); dead = [i for i in range(n) if np.abs(proj_fixed(F, np.where(np.arange(n) == i, th * (1 + 1e-3) + 1e-6 * (th == 0), th), b, fc)).max() < 1e-8 or abs(th[i]) < 1e-8]
    return ("junk" if sz.min() < 1e-6 or dead else "exact"), float(err)
def common_theta(g, z0, X, f):
    def res(th): A = np.c_[np.ones(len(f)), np.array([np.broadcast_to(np.asarray(v, dtype=float), f.shape) for v in g(list(th), list(X.T))]).T]; A = np.clip(np.nan_to_num(A, nan=1e6, posinf=1e12, neginf=-1e12), -1e12, 1e12); w = np.abs(A).max(0) + 1e-300; return np.nan_to_num((A / w @ np.linalg.lstsq(A / w, f, rcond=1e-14)[0] - f) / np.abs(f).max(), nan=1e3)
    return least_squares(res, z0, method="trf", x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=60).x
def proj_fixed(F, th, b, fc): return (np.c_[np.ones(len(fc)), F(th).T] @ b - fc) / np.abs(fc).max()
def rows(W):
    import rand_base as RB, bl_grid as BL, bench_classic as BC, new_forms as NF, bench_rand as BR
    P = lambda f: [json.loads(l) for l in open(f)]; N40 = [(n, l, k) for n, l, k in itertools.product(NF.NEW, BC.LVL, (0, 1, 2))]; FT = list(itertools.product(BC.T, (0, 1, 2)))
    like = lambda s, i: (lambda D: (D["Xt"], D["ft"], 1e-6))(RB.like(s, i)); rnd = lambda c, k: (lambda D: (D["Xt"], D["ft"], 1e-6))((BR.sim_rand if "rand_rand" in c else BR.rand_classic)(k))
    cl = lambda n, l, k: (*BC.data(n, l, k)[2:], 1e-6); bl = lambda s, c, k: (lambda D: (D[2], D[3], D[6]))(BL.data(s, c, k))
    for i in range(4):
        for r in P(f"{W}/bl-grid/results/blgrid_{i}.jsonl"):
            if r["method"] in ("pysr", "operon", "bms", "gplearn", "sissopp", "pysr_pois") and r["suite"] != "single": yield "bl_grid", r["suite"], r["method"], f"{r['case']}|{r['seed']}", r["exact"], r["expr"], 300, (lambda r=r: bl(r["suite"], r["case"], r["seed"]))
    for f in ("bl-ref/results/bl_ref_classic.jsonl", "bl-ref/results/bl_ref_classic_sissopp.jsonl", "bl-ref/results/fm_classic.jsonl"):
        for r in P(f"{W}/{f}"): yield os.path.basename(f)[:-6], "classic", r["method"], f"{r['target']}|{r['noise']}|{r['seed']}", r["recovered"], r["expr"], 400, (lambda r=r: cl(r["target"], r["noise"], r["seed"]))
    names35 = [n for n in NF.NEW if n[:3] not in ("N05", "N06", "N11", "N18", "N26")]
    for r in P(f"{W}/rand-bench-2/results/rand_base.jsonl"):
        i = r["seed"]; key = r["truth"] if r["suite"] in ("new_forms", "classic") else ""
        get = (lambda i=i, k=key: like("new_forms", N40.index((k, BC.LVL[i // 3 % 2], i % 3)))) if r["suite"] == "new_forms" else (lambda i=i, s=r["suite"]: like(s, i)) if r["suite"] in ("classic", "fair_term") else (lambda s=r["suite"], i=i: rnd(s, i))
        yield "rand_base60", "random" if r["suite"].startswith("rand_") else r["suite"], r["method"], f"{r['truth'][:60]}|{i}", r["strict"], r["expr"], 400, get
    for f in sorted(glob.glob(f"{W}/grid-*/results/grid_*.jsonl")):
        if "grid_host" in f or f.endswith("_cal.jsonl"): continue
        for r in P(f):
            s, c, k = r["suite"], r["case"], r["seed"]
            if r["method"].split("_")[0] in ("boom", "susier", "lasso") or s in ("nguyen", "linreg") or s.startswith("srbench") or not r["expr"] or r["status"] == "crash": continue
            get = (lambda c=c, k=k: like("new_forms", [(f"{n}|{l}", q) for n, l, q in N40].index((c, k)))) if s == "new_forms" else (lambda c=c, k=k: like("fair_term", FT.index((c, k)))) if s == "fair_term" else (lambda c=c, k=k: rnd(c, k)) if s == "random" else (lambda s=s, c=c, k=k: bl(s, c, k))
            yield "grid", s, r["method"], f"{c}|{k}", r["exact"], r["expr"], 2000 if r["method"] == "gplearn" else 10 ** 6 if r["method"] == "bms" and s in ("fair_term", "random") else 400, get
if __name__ == "__main__":
    np.seterr(all="ignore")
    if sys.argv[1] == "report":
        R = [json.loads(l) for f in sys.argv[2:] for l in open(f)]; C = collections.Counter((r["src"], r["suite"], r["method"], r["stored"], r["v"]) for r in R)
        for k in sorted({k[:3] for k in C}): g = lambda st, *v: sum(C[(*k, st, a)] for a in v); print(*k, f"stored exact {sum(C[(*k, True, v)] for v in ('exact', 'junk', 'no', 'skip', 'nonfinite', 'truncated'))} of {sum(n for q, n in C.items() if q[:3] == k)} | FALSE NEG {g(False, 'exact')} | lenient pass (junk) {g(True, 'junk')} | stored exact not confirmed {g(True, 'no', 'skip', 'nonfinite')} | truncated ok/rej {g(True, 'truncated')}/{g(False, 'truncated')}")
        for r in R:
            if r["stored"] != (r["v"] == "exact") and r["v"] not in ("truncated", "skip"): print("NEG " if not r["stored"] else "PASS", r["src"], r["suite"], r["method"], r["case"], r["v"], r["err"], "|", r["expr"][:140])
        sys.exit()
    k, n = map(int, sys.argv[2].split("/")); skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # rows already written
    only = os.environ.get("ONLY", "").split(",")  # e.g. ONLY="grid random pysr,grid random bms"
    for i, (src, s, m, c, ex, expr, cut, get) in enumerate(q for q in rows(sys.argv[1]) if only == [""] or " ".join(q[:3]) in only):
        if i % n != k or i // n < skip: continue
        v, err = "truncated", None
        if len(expr) < cut:
            Xc, fc, tol = get(); xs = sp.symbols(f"x1:{Xc.shape[1] + 1}", **({"positive": True} if Xc.min() > 0 else {"real": True})); e = sp.sympify(expr, locals={f"x{j + 1}": x for j, x in enumerate(xs)} | {f"X{j}": x for j, x in enumerate(xs)} | dict(re=lambda a: a))
            v, err = common(e, xs, np.asarray(Xc, float), np.asarray(fc, float), tol) if isinstance(e, sp.Expr) and e.free_symbols and not e.has(sp.zoo, sp.nan, sp.I) else ("nonfinite", None)
        print(json.dumps(dict(src=src, suite=s, method=m, case=c, stored=bool(ex), v=v, err=err, expr=expr[:200])), flush=True)
