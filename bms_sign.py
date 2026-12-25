"""Do stored BMS equations hold the lost sign?  BMS writes the square of a negated term as "-(a) ** 2", computes with that text (= -(a^2)), but our adapters read the tree, pow2(-(a)) = +a^2.
Read-only on the stored rows; run in a checkout of grid-mae (its data loaders).  usage: python bms_sign.py OUT.jsonl
raw   BMS's raw text is stored: read as BMS computes it, compared with the stored equation on the training inputs, the training error of both
r2    no raw text, but the R2 of BMS's OWN prediction is stored: the equation must reproduce it
fit   neither: BMS's constants are least-squares fits, so no sign change of a constant or a square, and no refit, may lower the training error"""
import sys, re, json, subprocess, collections, itertools, multiprocessing, numpy as np, scipy.optimize, scipy.special, sympy as sp, grid_mae as M, srbench as SB
J = lambda b, f: [json.loads(l) for l in subprocess.run(["git", "show", f"origin/{b}:results/{f}.jsonl"], capture_output=True, text=True, check=True).stdout.splitlines()]
GRID = {"grid-bms-a": "classic wide poisson autofe odd classic_raw120 poisson_raw120", "grid-bms-b": "new_forms fair_term nguyen new_forms_raw120 nguyen_raw120", "grid-bms-c": "random random600", "bl-grid": "random120 linreg120"}
SRB = [("grid-bms-a", "srb_bms120ref"), ("srbench", "srb_run600"), ("srbench", "srb_bms600_n001"), ("srbench", "srb_bms600_n001b"), ("srbench", "srb_run")]
def fixed(s):  # pow2(ARG) -> (ARG ** 2), pow3(ARG) -> (ARG ** 3): BMS's own text, pr(show_pow=False)
    while m := re.search(r"pow([23])\(", s):
        i = j = m.end(); d = 1
        while d: d += {"(": 1, ")": -1}.get(s[j], 0); j += 1
        s = f"{s[:m.start()]}({s[i:j - 1]} ** {m[1]}){s[j:]}"
    return s
FAC = lambda a: scipy.special.factorial(a)
def text(s, P): c = compile(s, "raw", "eval"); return lambda X: np.broadcast_to(np.asarray(eval(c, M.NS | dict(abs=np.abs, fac=FAC, pow2=np.square, pow3=lambda a: a ** 3) | {k: float(v) for k, v in P.items()} | {f"x{j + 1}": z for j, z in enumerate(X.T)}), float), len(X))
mse = lambda f, X, y: float(np.mean((f(X) - y) ** 2)); r2 = lambda f, X, y: float(1 - np.sum((np.nan_to_num(f(X), nan=0, posinf=0, neginf=0) - y) ** 2) / np.sum((y - y.mean()) ** 2))
MOD = lambda old: [dict(gamma=lambda a: scipy.special.gamma(a + old)), "numpy"]  # old: rows whose fac(z) was stored as gamma(z), read as gamma(z + 1)
def fit(expr, X, y, old):  # lowest training error after one sign change, and after a refit with a free factor on every even power
    S = sp.symbols(f"x1:{X.shape[1] + 1}"); e = sp.sympify(expr, locals={str(s): s for s in S}); base = np.mean((sp.lambdify(S, e, MOD(old))(*X.T) - y) ** 2) if e.free_symbols else np.mean((float(e) - y) ** 2); best = (base, "none")
    nodes = [a for a in e.atoms(sp.Float)] + [a for a in e.atoms(sp.Pow) if a.exp.is_Integer and int(a.exp) % 2 == 0]
    for a in nodes: v = np.mean((np.asarray(sp.lambdify(S, e.xreplace({a: -a}), MOD(old))(*X.T), float) - y) ** 2); best = min(best, (v if np.isfinite(v) else np.inf, str(a)))
    q = sp.symbols(f"q0:{len(nodes)}"); fl = [(a, s) for a, s in zip(nodes, q) if a.is_Float]; g = e.xreplace({a: s * a for a, s in zip(nodes, q) if not a.is_Float}); g = g.xreplace(dict(fl)); z0 = np.array([float(a) if a.is_Float else 1. for a in nodes])
    if len(q): f = sp.lambdify(S + q, g, MOD(old)); w = np.where(z0 == 0, 1, np.abs(z0)); res = lambda t: np.nan_to_num(np.broadcast_to(f(*X.T, *(t * w)), len(y)) - y, nan=1e6, posinf=1e6, neginf=-1e6); lo = float(np.mean(res(scipy.optimize.least_squares(res, z0 / w, method="trf", max_nfev=200).x) ** 2))
    else: lo = base
    return float(base), float(best[0]), best[1], min(lo, float(base))
def job(a):
    np.seterr(all="ignore"); src, r = a; o = dict(src=src); srb = "problem" in r
    s, c, k = (f"srbench{int(r['noise'] > 0)}", r["problem"], r["seed"]) if srb else ("linreg", r["regime"], r["seed"]) if "regime" in r else (r["suite"], r["case"], r["seed"]); o |= dict(suite=s, case=c, seed=k, budget=r.get("budget")); e = r.get("model" if srb else "expr") or ""
    if "error" in r or r.get("status", "ok") != "ok" or not e: return o | dict(kind="failed run")
    if srb: X, y, Xt, yt, ft, _, cols = SB.load(c, r["noise"], k); cols = [str(v) for v in cols]
    else: X, y, pts = M.data(s, c, k); cols = None
    B = r.get("bms_raw") or r; old = src in ("grid_bms_random", ) and not (c == "rand_rand" and k in (23, 31, 128)); f = M.formula(e, "cols" if srb else "x1", old, cols); v = float(y.var())
    if "raw" in B:
        P = B["par_values"]; P = P.get("d0", P); t = fixed(B["raw"]); g, h = text(t, P), text(B["raw"], P); d = float(np.nanmax(np.abs(g(X) - f(X)))) / v ** .5
        return o | dict(kind="raw", pattern=bool(re.search(r"pow2\(-", B["raw"])), differs=not d < 1e-6, gap=d, tree_gap=float(np.nanmax(np.abs(h(X) - f(X)))) / v ** .5, mse_stored=mse(f, X, y) / v, mse_bms=mse(g, X, y) / v, raw=B["raw"], bms_text=t, expr=e)
    if srb: a, b = (r2(f, Xt, yt), r2(f, Xt, ft)); d = max(abs(a - r["r2_test"]) / max(1e-9, abs(1 - r["r2_test"])), abs(b - r["r2_clean"]) / max(1e-9, abs(1 - r["r2_clean"]))); return o | dict(kind="r2", gap=d, differs=not d < 1e-3, r2=(a, r["r2_test"], b, r["r2_clean"]), expr=e)
    if "r2" in r: b = r2(f, *pts[0]); d = abs(b - r["r2"]) / max(1e-9, abs(1 - r["r2"])); return o | dict(kind="r2", gap=d, differs=not d < 1e-3, r2=(b, r["r2"]), expr=e)
    b, w, who, lo = fit(e, X, y, old); return o | dict(kind="fit", mse_stored=b / v, flip=w / b if b else 1., who=who, refit=lo / b if b else 1., differs=bool(b > 1e-10 * v and min(w, lo) < .97 * b), expr=e)
if __name__ == "__main__":
    A = [(f"grid_bms_{f}", r) for b, fs in GRID.items() for f in fs.split() for r in J(b, f"grid_bms_{f}")] + [(f, r) for b, f in SRB for r in J(b, f) if r["method"] == "bms" and r["problem"] in M.SUB]
    with multiprocessing.Pool(4) as p, open(sys.argv[1], "w") as h:
        for o in p.imap_unordered(job, A, chunksize=4): h.write(json.dumps(o) + "\n"); h.flush()
    R = [json.loads(l) for l in open(sys.argv[1])]; assert len(R) == len(A); T = collections.defaultdict(collections.Counter)
    for o in R: T[o["src"], o["suite"], o["kind"]].update(rows=1, pattern=int(o.get("pattern", False)), differs=int(o.get("differs", False)))
    for k, c in sorted(T.items()): print(*k, dict(c))
