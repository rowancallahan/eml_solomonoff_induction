"""Core symbolic regression benchmark: products, ratios, powers, low polynomials, interaction models (development data, seeds 720,000-739,999).
usage: python core_poly.py run METHOD [FIRST N] (4 fits in parallel, resumable; default 720000 108) -> results/core_METHOD.jsonl | one METHOD SEED | list | table
  METHOD: v2 pysr bms sissopp lasso2 lasso3 ols2 ols3 (equations), gbm tabpfn median oracle (references; oracle = OLS on the true terms).   needs BMS_DIR and the conda env `ref` (sissopp)
Data: truth = a + sum c_k monomial_k over a random box; every term has sd U(.5, 1.5) and a random sign.  Boxes: positive (lo U(.2, 1), width U(2, 4)), or for forms without a ratio half the time symmetric (+-U(1, 3)).
  seed -> form x {alone, + 1-3 linear terms} in turn (36 cells), and N, p, SNR, noise from a shuffled list with equal shares.  normal: sd = sd(f) / SNR; lognormal: f > 0 by the intercept, y = f exp(s e), s = sd(f) / (SNR rms(f)).
exact (same rule for every method): the model expands to exactly the true monomials, or, with all its constants refit to the noise-free f on Xt, equals f to 1e-6 with no more terms than the truth, no term ~ 0 and no constant ~ 0.
mae_in / mae_ex: mean |model - f| / mean |median(y_train) - f| on 2000 points of the box / with the true inputs in [hi, hi + .4 (hi - lo)] (notes/grid_mae.md); failure or non-finite = 1.
Budget 120 reference s (v2 and tabpfn: cap 300, secs stored, so 120 s can be read off) x host factor (median wall of 4 parallel `rand_like.py fair_term 109` / 20.3); secs = raw / factor."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
os.environ.update(JULIA_PKG_SERVER="", JULIA_NUM_THREADS="1", PYTHON_JULIACALL_THREADS="1")
import sys, json, time, itertools, subprocess, tempfile, warnings, numpy as np
from multiprocessing.pool import ThreadPool
FORMS = ("prod2", "prod3", "ratio", "ratio3", "ratio3sq", "square", "cube", "poly2", "poly3", "poly4", "quad2", "quad3", "quad4", "quad5", "sparsequad", "inter1", "inter2", "inter3")
CELLS = [(f, l) for l in (0, 1) for f in FORMS]; COND = list(itertools.product((50, 200, 1000, 5000), (0, 10, 50), (2, 5, 20), ("normal", "lognormal"))); CAP = dict(v2=300, tabpfn=300)

def monomials(form, rng):  # -> list of {input: power}
    q = lambda d: [{j: 1} for j in range(d)] + [{j: 2} for j in range(d)] + [{i: 1, j: 1} for i, j in itertools.combinations(range(d), 2)]
    if form in ("prod2", "prod3"): return [{j: 1 for j in range(int(form[4]))}]
    if form[:5] == "ratio": return [dict(ratio={0: 1, 1: -1}, ratio3={0: 1, 1: 1, 2: -1}, ratio3sq={0: 1, 1: 1, 2: -2})[form]]
    if form in ("square", "cube"): return [{0: 2 + (form == "cube")}]
    if form[:4] == "poly": return [{0: k} for k in range(1, int(form[4]) + 1)]
    if form[:4] == "quad": return q(int(form[4]))
    if form == "sparsequad":
        Q = q(int(rng.integers(2, 6)))
        while True:
            k = rng.random(len(Q)) < .4
            if k.sum() >= 2 and any(sum(m.values()) == 2 for m, a in zip(Q, k) if a): return [m for m, a in zip(Q, k) if a]
    d = int(rng.integers(3, 6)); P = list(itertools.combinations(range(d), 2)); return [{j: 1} for j in range(d)] + [dict.fromkeys(P[i], 1) for i in rng.choice(len(P), int(form[5]), replace=False)]
def col(m, X): return np.prod([X[:, j] ** float(k) for j, k in m.items()], axis=0)
def name(m): return "*".join(f"x{j + 1}" + (f"**{k}" if k != 1 else "") for j, k in sorted(m.items()))
def data(seed):
    assert 720_000 <= seed < 740_000; block, i = divmod(seed - 720_000, 36); rng = np.random.default_rng(seed); form, lin = CELLS[i]
    N, p, snr, noise = [COND[j] for b in range(3) for j in np.random.default_rng([block // 6, b, 5]).permutation(72)][(seed - 720_000) % 216]
    M = monomials(form, rng); used = sorted({j for m in M for j in m}); new = max(used) + 1
    for _ in range(int(rng.integers(1, 4)) if lin else 0):  # a linear term: an input of the form without one (1/2), else a new input
        free = [j for j in used if {j: 1} not in M]; j = int(rng.choice(free)) if free and rng.random() < .5 else new; M.append({j: 1}); used = sorted({*used, j}); new = max(used) + 1
    used = sorted({j for m in M for j in m}); p = max(p, len(used)); pos = rng.permutation(p)[:len(used)]; M = [{int(pos[used.index(j)]): k for j, k in m.items()} for m in M]
    ratio = any(k < 0 for m in M for k in m.values()); sym = not ratio and rng.random() < .5; h = rng.uniform(1, 3, p); lo = -h if sym else rng.uniform(.2, 1, p); hi = h if sym else lo + rng.uniform(2, 4, p)
    T = sorted(int(j) for j in pos); X, Xt, Xe, Z = [rng.uniform(lo, hi, (n, p)) for n in (N, 2000, 2000, 20000)]; Xe[:, T] = rng.uniform(hi[T], (hi + .4 * (hi - lo))[T], (2000, len(T)))
    c = rng.choice([-1, 1], len(M)) * rng.uniform(.5, 1.5, len(M)) / np.array([col(m, Z).std() for m in M]); g = lambda X: np.column_stack([col(m, X) for m in M]) @ c
    a = float(rng.normal() * g(Z).std()); a = float(.2 * g(Z).std() - min(g(W).min() for W in (Z, X, Xt))) if noise == "lognormal" else a; f = lambda X: a + g(X); fx, e = f(X), rng.standard_normal(N)
    y = fx + f(Z).std() / snr * e if noise == "normal" else fx * np.exp(f(Z).std() / snr / np.sqrt(np.mean(f(Z) ** 2)) * e)
    D = np.column_stack([np.ones(N)] + [col(m, X) for m in M]); b = np.linalg.lstsq(D, y, rcond=None)[0]; df = N - D.shape[1]; assert df > 0 and (noise == "normal" or y.min() > 0)
    tmin = float(np.abs(b / np.sqrt(np.diag(np.linalg.pinv(D.T @ D)) * np.sum((y - D @ b) ** 2) / df))[1:].min())  # smallest |t| of a true term in the OLS fit of the truth: how visible the truth is
    return dict(X=X, y=y, Xt=Xt, ft=f(Xt), Xe=Xe, fe=f(Xe), M=M, c=c, a=a, noise=noise, meta=dict(seed=seed, form=form, lin=lin, N=N, p=p, snr=snr, noise=noise, box="sym" if sym else "pos", K=len(M), tmin=round(tmin, 2), truth=" + ".join([f"{a:.4g}"] + [f"{k:.4g}*{name(m)}" for k, m in zip(c, M)])))

# ---------------------------------------------------------------- methods: (D, budget s) -> prediction function, expression (sympy | {monomial: coef} | None), extra columns
def symbols(X): import sympy as sp; return sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if X.min() > 0 else {"real": True}))
def lam(e, xs): import sympy as sp; f = sp.lambdify([xs], e, ["numpy", "scipy"]); return lambda X: np.broadcast_to(np.asarray(f(list(X.T)), float), len(X))
def v2(D, B):
    import bench_unified as U, bench_suites as BS, graph_eml as G, sympy as sp
    t = time.time(); g, r = U.fit(D["X"], D["y"], D["noise"], seed=D["meta"]["seed"], budget=B, max_gb=3.5); secs = time.time() - t; st = r["st"]; xs = symbols(D["X"]); K = len(st.trees); it = iter(st.v[1 + K:])
    eta = sp.Float(st.v[0]) + sum(sp.Float(b) * BS.sym(e, xs, it) for b, e in zip(st.v[1:], st.trees)); ex = dict(secs=secs, key=U.key(st), rule_noise=r["noise"], roots=[G.show(e) for e in st.trees], size=sum(len(G.nodes(e)) for e in st.trees))
    for q, z in (("rule", r), ("gen", g)):  # score of the truth (not for an answer without a graph search)
        if not hasattr(z["m"], "Pf"): continue
        z["m"].t_end = np.inf; s, u = z["st"], truth(z["m"], D["M"]); ex |= {f"lp_{q}": s.lp, f"lpr_{q}": s.lpr, f"lp_true_{q}": u.lp, f"lpr_true_{q}": u.lpr, f"empty_{q}": z["m"].state(0, []).lp}
    if getattr(r["m"], "beta", None):  # branch one-framework, linear answer: its author's main rule, the joint MAP of (subset, dense term), coefficients = posterior mean in that state (shape_map.py)
        import linear as L; f = r["m"].linear; q, h = f["m"], f["h"]; lp, d, S, w = max(((L.logsumexp(w), d, S, w) for S, z in q.seen.items() for d, w in ((0, z[:1]), (1, z[1:]))), key=lambda t: t[0]); w = np.exp(w - lp)
        b = sum(w[i, t] * q.coef((i + d, t), list(S)) for i in range(len(w)) for t in range(w.shape[1])) / q.sd; a = q.ym - q.mu @ b; J = np.flatnonzero(b); return lambda X: a + X @ b, sp.Float(a) + sum(sp.Float(b[j]) * xs[j] for j in J), ex | dict(linear=True, dense=int(d), key=" + ".join(f"x{j + 1}" for j in J), roots=[f"x{j + 1}" for j in J], size=len(J))
    return lambda X: U.pred(st, X), sp.exp(eta) if st.top else eta, ex
def tree(m):  # cheapest graph of a monomial
    pw = {1: lambda x: x, 2: lambda x: ("sq", x), 3: lambda x: ("cube", x), 4: lambda x: ("sq", ("sq", x))}; f = lambda s: [pw[abs(k)](("x", j)) for j, k in sorted(m.items()) if k * s > 0]
    pr = lambda L: L[0] if len(L) == 1 else ("mul", pr(L[:-1]), L[-1]); return ("div", pr(f(1)), pr(f(-1))) if f(-1) else pr(f(1))
def truth(m, M):  # best scored state among: the true sum of monomials; for one monomial also exp(a + sum b_j ln x_j)
    import graph_eml as G; rep = lambda e: m.rep.get(G.fkey(G.ev(e, m.Pf, None)), e); S = [m.state(0, [(rep(getattr(G, "norm", G.canon)(tree(q))), ()) for q in M])]
    if len(M) == 1 and m.X.min() > 0 and m.y.min() > 0: S.append(m.state(1, [(rep(("ln", ("x", j))), ()) for j in M[0]]))
    return max(S, key=lambda s: s.lp)
def package(f):
    def run(D, B): import rand_base as R; R.BUDGET = round(B); xs = symbols(D["X"]); R.SYM = lambda p: xs; t = time.time(); e = f(R, D); return lam(e[0], xs), e[0], dict(secs=time.time() - t)
    return run
pysr, bms = package(lambda R, D: R.pysr(D["X"], D["y"], D["meta"]["seed"])), package(lambda R, D: R.bms(D["X"], D["y"], D["meta"]["seed"]))
def sissopp(D, B):
    import sympy as sp; d = tempfile.mkdtemp(); np.save(f"{d}/X.npy", D["X"]); np.save(f"{d}/y.npy", D["y"]); xs = symbols(D["X"]); t = time.time()
    o = subprocess.run([os.path.expanduser("~/miniconda/envs/ref/bin/python"), "sisso_ref.py", f"{d}/X.npy", f"{d}/y.npy"], check=True, capture_output=True, text=True).stdout; secs = time.time() - t
    e = sp.sympify(o.strip().splitlines()[-1], locals={str(s): s for s in xs}); return lam(e, xs), e, dict(secs=secs)
def linear(deg, kind):
    def run(D, B):
        from sklearn.linear_model import LassoCV, LinearRegression; from sklearn.preprocessing import PolynomialFeatures, StandardScaler; from sklearn.pipeline import make_pipeline
        t = time.time(); m = make_pipeline(PolynomialFeatures(deg, include_bias=False), StandardScaler(), LassoCV(cv=5, max_iter=20000) if kind == "lasso" else LinearRegression()).fit(D["X"], D["y"]); secs = time.time() - t
        b, s = m[-1].coef_ / m[1].scale_, m[-1].coef_; return m.predict, {frozenset((j, int(k)) for j, k in enumerate(m[0].powers_[i]) if k): float(b[i]) for i in np.flatnonzero(np.abs(s) > 1e-8 * D["y"].std())}, dict(secs=secs)
    return run
lasso2, lasso3, ols2, ols3 = linear(2, "lasso"), linear(3, "lasso"), linear(2, "ols"), linear(3, "ols")
def gbm(D, B): from sklearn.ensemble import GradientBoostingRegressor as M; t = time.time(); return M(n_estimators=300, max_depth=3, learning_rate=.05, subsample=.7, random_state=0).fit(D["X"], D["y"]).predict, None, dict(secs=time.time() - t)
def tabpfn(D, B):
    from tabpfn import TabPFNRegressor; from tabpfn.constants import ModelVersion; t = time.time()
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", ignore_pretraining_limits=True).fit(D["X"], D["y"]); D["Xt"], D["ft"], D["Xe"], D["fe"] = D["Xt"][:500], D["ft"][:500], D["Xe"][:500], D["fe"][:500]; return m.predict, None, dict(secs=time.time() - t)
def median(D, B): return lambda X: np.full(len(X), np.median(D["y"])), None, dict(secs=0)
def oracle(D, B): A = lambda X: np.column_stack([np.ones(len(X))] + [col(m, X) for m in D["M"]]); b = np.linalg.lstsq(A(D["X"]), D["y"], rcond=None)[0]; return lambda X: A(X) @ b, None, dict(secs=0)

# ---------------------------------------------------------------- score
def expand(e, xs, Xt, ft):  # monomials of a rational expression with a one-term denominator (relative size > 1e-6), else None
    import sympy as sp; ix = {s: j for j, s in enumerate(xs)}; out = {}
    if e.atoms(sp.Function) or any(not q.exp.is_Integer or abs(q.exp) > 6 for q in e.atoms(sp.Pow)): return None
    for m, c in sp.expand(e).as_coefficients_dict().items():
        k, m = m.as_independent(*xs, as_Add=False); d = m.as_powers_dict()
        if m == 1: continue
        if any(b not in ix for b in d): return None
        q = {ix[b]: int(n) for b, n in d.items()}
        if abs(float(c * k)) * col(q, Xt).std() > 1e-6 * ft.std(): out[frozenset(q.items())] = float(c * k)
    return out
def refit(e, xs, X, f, T):  # rand_base.score plus: no constant ~ 0 after the refit; T = number of true terms
    import sympy as sp; from scipy.optimize import least_squares; terms = [t for t in sp.Add.make_args(e) if t.free_symbols]
    if not terms or min(len(terms), sum(bool(t.free_symbols) for t in sp.Add.make_args(sp.expand(e)))) > T: return False, None
    cs = sorted({c for t in terms for c in t.atoms(sp.Float)}, key=str); k = sp.symbols(f"k0:{len(cs) + 1}"); g = sp.lambdify([k, xs], [t.subs(dict(zip(cs, k))) for t in terms], "numpy"); m = len(terms)
    F = lambda th: np.array([np.broadcast_to(np.asarray(v, float), f.shape) for v in g([*th, 0], X.T)]); k0 = np.array([float(c) for c in cs]); A = F(k0)
    if not np.isfinite(A).all(): return False, None
    s = np.abs(f).max(); res = lambda v: np.nan_to_num((v[0] + v[1:1 + m] @ F(v[1 + m:]) - f) / s, nan=1e3, posinf=1e3, neginf=-1e3); v = np.r_[np.linalg.lstsq(np.c_[np.ones(len(f)), A.T], f, rcond=None)[0], k0]
    if len(k0): v = least_squares(res, v, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000).x
    err = float(np.abs(res(v)).max()); sz = np.abs(v[1:1 + m]) * F(v[1 + m:]).std(1) / f.std(); return bool(err < 1e-6 and sz.min() > 1e-6 and (np.abs(v[1 + m:]) > 1e-6).all()), err
def one(method, seed, B):
    warnings.filterwarnings("ignore"); np.seterr(all="ignore"); D = data(seed); f, e, ex = globals()[method](D, B); out = dict(ex); med = np.median(D["y"])
    for k, X, y in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])): m = float(np.abs(f(X) - y).mean() / np.abs(med - y).mean()); q = float(((f(X) - y) ** 2).mean() / ((med - y) ** 2).mean()); out |= {f"mae_{k}": m if np.isfinite(m) else 1., f"mse_{k}": q if np.isfinite(q) else 1.}
    T = {frozenset(m.items()) for m in D["M"]}; xs = symbols(D["X"])
    if isinstance(e, dict): out |= dict(expr=" + ".join(f"{c:.6g}*{name(dict(q))}" for q, c in e.items()) if len(e) <= 3000 else f"dense, {len(e)} terms", n_terms=len(e), exact=set(e) == T)
    elif e is not None: out |= dict(expr=str(e))
    print("ROW " + json.dumps(out), flush=True)
    if e is not None and not isinstance(e, dict):  # may be slow: a killed check leaves the row with exact = False, status check_timeout
        mono = expand(e, xs, D["Xt"], D["ft"]); ok = mono is not None and set(mono) == T; r = (ok, None) if ok else refit(e, xs, D["Xt"], D["ft"], len(T)); print("ROW " + json.dumps(out | dict(exact=bool(r[0]), maxerr=r[1], n_terms=None if mono is None else len(mono), checked=True)), flush=True)
def factor():
    def cal(_): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], check=True, capture_output=True); return time.time() - t
    with ThreadPool(4) as P: return float(np.median(P.map(cal, range(4))) / 20.3)
def job(a):
    method, seed, F = a; cap = CAP.get(method, 120) * F; B = 120 * F; t = time.time()
    p = subprocess.run(["bash", "-c", f'ulimit -v {16000000 if method in ("pysr", "tabpfn", "lasso3", "ols3") else 10000000}; exec timeout -s KILL {round(cap + 60 * F + 60)} "$@"', "_", sys.executable, "core_poly.py", "one", method, str(seed), str(B)], capture_output=True, text=True); wall = time.time() - t
    L = [json.loads(l[4:]) for l in p.stdout.splitlines() if l[:4] == "ROW "]; row = dict(method=method, **data(seed)["meta"], status="ok", exact=False, mae_in=1., mae_ex=1., mse_in=1., mse_ex=1., expr="", secs=wall)
    if L: row |= L[-1]; row["status"] = "ok" if not p.returncode else "check_timeout"
    else: row["status"] = "timeout" if wall >= cap else "oom" if any(s in p.stderr for s in ("MemoryError", "bad_alloc", "Unable to allocate")) else "crash: " + p.stderr[-300:]
    if row["secs"] > cap * 1.15 + 5 and row["status"] != "timeout": row |= dict(late=True)
    return row | dict(host=round(F, 2), secs=round(row["secs"] / F, 1), secs_raw=round(row["secs"], 1))
def run(method, first=720000, n=108, out=None):
    out = out or f"results/core_{method}.jsonl"; done = {json.loads(l)["seed"] for l in open(out)} if os.path.exists(out) else set(); S = [s for s in range(int(first), int(first) + int(n)) if s not in done]; F = float(os.environ.get("HOST_FACTOR") or factor())
    with ThreadPool(int(os.environ.get("NPROC", 4))) as P, open(out, "a") as f:
        for r in P.imap_unordered(job, [(method, s, F) for s in S]): f.write(json.dumps(r) + "\n"); f.flush()
if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    elif sys.argv[1] == "list": [print(json.dumps(data(s)["meta"])) for s in range(720000, 720108)]
    else: run(*sys.argv[2:])
