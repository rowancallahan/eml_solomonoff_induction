"""Baselines: automatic feature engineering (autofeat, SISSO-style), GP symbolic regression (Operon), Bayesian Machine
Scientist (BMS), tabular foundation model (TabPFN v2) and time-series foundation model (Chronos-Bolt small).
usage: python baselines_fm.py fe TRUTH [METHODS] >> results/fm_autofe.jsonl      autofe truths (bench_autofe.sim)
       python baselines_fm.py classic [METHODS] >> results/fm_classic.jsonl      40 equations (bench_classic.data)
       python baselines_fm.py tab >> results/fm_tabpfn.jsonl                     in-distribution vs extrapolation R^2
       python baselines_fm.py ts >> results/fm_chronos.jsonl                     forecasting vs our learned ODE
       python baselines_fm.py lin [METHODS] >> results/fm_linreg.jsonl           sparse linear regression p=100..1000 (bench_linreg)
       python baselines_fm.py table | plot
Recovery criteria are the ones of bench_autofe.score_run (term-key set) and bench_classic.refit_sympy (refit floats)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, glob, itertools, warnings, numpy as np, sympy as sp, pandas as pd
warnings.filterwarnings("ignore")
pd.Series.ravel = lambda s, *a: s.to_numpy().ravel(*a)  # autofeat 2.1.1 vs pandas 3
BMS_DIR = os.environ.get("BMS_DIR", "/tmp/claude-0/s/698086570840/scratchpad/ext/bms_orig")  # bitbucket.org/rguimera/machine-scientist
C4 = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
SYM = lambda p: sp.symbols(f"x1:{p + 1}", positive=True)
NS = dict(exp=np.exp, log=np.log, sqrt=np.sqrt, sin=np.sin, cos=np.cos, Abs=np.abs, abs=np.abs, pi=np.pi, E=np.e)

# ---------------------------------------------------------------- SISSO-style (ours)
def sisso(X, y, K=1000, n3=150, dmax=6):
    """Features {+,-,*,/,exp,log,sqrt,^2} of x_j, 2 rounds; SIS |corr| -> top K (deduplicated); exact l0 for 1-2 descriptors
    over the K, 3 over the top n3 + 50 most residual-correlated, greedy 4..dmax; dimension by BIC. Returns (names, coef)."""
    N, p = X.shape; yc = y - y.mean()
    def un(n, v):
        o = [(f"({n})**2", v * v)]
        if v.max() < 30: o.append((f"exp({n})", np.exp(v)))
        if v.min() > 0: o += [(f"log({n})", np.log(v)), (f"sqrt({n})", np.sqrt(v))]
        return o
    BIN = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b), ("/", lambda a, b: a / b), ("\\", lambda a, b: b / a)]
    bn = lambda o, a, b: f"({b}/{a})" if o == "\\" else f"({a}{o}{b})"
    P = [(f"x{j + 1}", X[:, j]) for j in range(p)]
    with np.errstate(all="ignore"):
        F1 = P + [u for n, v in P for u in un(n, v)] + [(bn(o, a, b), f(u, w)) for (a, u), (b, w) in itertools.combinations(P, 2) for o, f in BIN]
        V1 = np.array([v for _, v in F1]); n1 = [n for n, _ in F1]
        def score(V):
            Vc = V - V.mean(-1, keepdims=True); nv = np.linalg.norm(Vc, axis=-1)
            ok = np.isfinite(V).all(-1) & (np.abs(V).max(-1) < 1e12) & (nv > 1e-9 * np.sqrt(N))
            return np.where(ok, np.abs(np.nan_to_num(Vc) @ yc) / np.where(ok, nv, 1) / np.linalg.norm(yc), -1)
        U = [u for n, v in F1[p:] for u in un(n, v)]; cand = [(s, ("f", i)) for i, s in enumerate(score(V1))]
        cand += [(s, ("u", i)) for i, s in enumerate(score(np.array([v for _, v in U])))]
        for i in range(len(F1)):
            for k, (o, f) in enumerate(BIN):
                cand += [(s, ("b", i, j, k)) for j, s in zip(range(i + 1, len(F1)), score(f(V1[i], V1[i + 1:])))]
        cand.sort(key=lambda c: -c[0]); names, vals = [], []
        def get(t):
            if t[0] == "f": return F1[t[1]]
            if t[0] == "u": return U[t[1]]
            o, f = BIN[t[3]]; return bn(o, n1[t[1]], n1[t[2]]), f(V1[t[1]], V1[t[2]])
        for s, t in cand[:4 * K]:
            if s < 0 or len(names) >= K: break
            n, v = get(t); names.append(n); vals.append(v)
    Fv = np.array(vals).T; Z = (Fv - Fv.mean(0)) / Fv.std(0); keep = []
    C = np.abs(Z.T @ Z) / N
    for i in range(Z.shape[1]):
        if not keep or C[i, keep].max() < 1 - 1e-8: keep.append(i)
    names, Fv, Z = [names[i] for i in keep], Fv[:, keep], Z[:, keep]; K = len(names)
    R, r = Z.T @ Z / N, Z.T @ (yc / yc.std()) / N
    def r2(S):
        RS = R[S[:, :, None], S[:, None, :]] + 1e-10 * np.eye(S.shape[1]); rS = r[S]
        v = np.einsum("mi,mi->m", rS, np.linalg.solve(RS, rS[..., None])[..., 0])
        bad = (np.abs(np.linalg.det(RS)) < 1e-8) | (v >= 1 - 1e-12) | ~np.isfinite(v); return np.where(bad, -np.inf, v)
    best = {}
    for D, pool in ((1, np.arange(K)), (2, np.arange(K))):
        S = np.array(list(itertools.combinations(pool, D))); v = r2(S); best[D] = (v.max(), list(S[v.argmax()]))
    res = yc - Fv[:, best[2][1]] @ np.linalg.lstsq(Fv[:, best[2][1]] - Fv[:, best[2][1]].mean(0), yc, rcond=None)[0]
    rc = np.abs(Z.T @ (res - res.mean())); pool = sorted(set(range(min(n3, K))) | set(np.argsort(-rc)[:50]))
    S = np.array(list(itertools.combinations(pool, 3))); v = r2(S); best[3] = (v.max(), list(S[v.argmax()]))
    for D in range(4, dmax + 1):
        S = np.array([best[D - 1][1] + [j] for j in range(K) if j not in best[D - 1][1]]); v = r2(S); best[D] = (v.max(), list(S[v.argmax()]))
    bic = {D: N * np.log(1 - b[0]) + D * np.log(N) for D, b in best.items()}; S = best[min(bic, key=bic.get)][1]
    M = np.c_[np.ones(N), Fv[:, S]]; c = np.linalg.lstsq(M, y, rcond=None)[0]
    return [names[i] for i in S], c

# ---------------------------------------------------------------- method wrappers: (sympy expr in x1..xp, predict fn)
def expr_of(names, coef, p, loc=None):
    loc = loc or {f"x{j + 1}": s for j, s in enumerate(SYM(p))}
    return sp.Float(coef[0]) + sum(sp.Float(c) * sp.sympify(n.replace("\\", "/"), locals=loc) for n, c in zip(names, coef[1:]))

def lam(expr, p):
    g = sp.lambdify([SYM(p)], expr, "numpy")
    return lambda X: np.broadcast_to(np.asarray(g(list(X.T)), float), (len(X),)).copy()

def m_sisso(X, y):
    names, c = sisso(X, y); e = expr_of(names, c, X.shape[1]); return e, lam(e, X.shape[1])

def m_autofeat(X, y):
    from autofeat import AutoFeatRegressor
    import autofeat.autofeat as af, sklearn.utils as su  # autofeat 2.1.1 vs scikit-learn >= 1.8
    import autofeat.featsel as fs
    af.check_array = fs.check_array = lambda X, force_all_finite=True, **k: su.check_array(X, ensure_all_finite=force_all_finite, **k)
    p = X.shape[1]; cols = [f"x{j + 1}" for j in range(p)]; m = AutoFeatRegressor(verbose=0, n_jobs=1).fit(pd.DataFrame(X, columns=cols), y)
    pm = m.prediction_model_; e = expr_of([str(c) for c in m.good_cols_], np.r_[pm.intercept_, pm.coef_], p)
    return e, lambda Xt: np.asarray(m.predict(pd.DataFrame(Xt, columns=cols)), float)

def m_operon(X, y, seed=0):
    from pyoperon.sklearn import SymbolicRegressor
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,constant,variable", objectives=["r2", "length"],
                          max_length=30, optimizer_iterations=10, max_evaluations=500000, max_time=60, n_threads=1, random_state=seed).fit(X, y)
    p = X.shape[1]; loc = {f"X{j + 1}": s for j, s in enumerate(SYM(p))} | dict(sqrt=sp.sqrt, log=sp.log, exp=sp.exp)
    e = sp.sympify(o.get_model_string(o.model_, 12), locals=loc); return e, lambda Xt: o.predict(Xt)

def m_bms(X, y, budget=120):
    sys.path[:0] = [BMS_DIR, BMS_DIR + "/Prior"]; from bms import BMS
    p = X.shape[1]; cols = [f"x{j + 1}" for j in range(p)]; npar = {1: 10, 2: 10, 3: 3, 4: 8, 5: 10}[p]
    b = BMS(pd.DataFrame(X, columns=cols), pd.Series(y), npar=npar, seed=0, quiet=True)
    b.sample(max_time=budget, quiet=True); t = b.mdl_model; pv = list(t.par_values.values())[0]
    loc = {c: s for c, s in zip(cols, SYM(p))} | {k: sp.Float(v) for k, v in pv.items()} | dict(pow2=lambda a: a ** 2, pow3=lambda a: a ** 3, fac=lambda a: sp.gamma(a + 1))
    e = sp.sympify(t.pr(show_pow=True), locals=loc)
    return e, lambda Xt: np.asarray(t.predict(pd.DataFrame(Xt, columns=cols)), float)

def m_pysr(X, y, budget=120):  # reference PySR (pip pysr), same operators as Operon; 120 s wall, serial
    from pysr import PySRRegressor
    p = X.shape[1]; names = [f"x{j + 1}" for j in range(p)]
    m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square"], maxsize=30, niterations=10**6,
                      timeout_in_seconds=budget, parallelism="serial", deterministic=True, random_state=0, verbosity=0, progress=False).fit(X, y, variable_names=names)
    return m.sympy().subs(dict(zip(sp.symbols(names), SYM(p)))), lambda Xt: m.predict(Xt)

def m_sissopp(X, y):  # reference SISSO++ 1.2.6 (conda-forge sissopp), worker sisso_ref.py in the conda env `ref`
    import subprocess, tempfile; d = tempfile.mkdtemp(); np.save(f"{d}/X.npy", X); np.save(f"{d}/y.npy", y)
    out = subprocess.run([os.path.expanduser("~/miniconda/envs/ref/bin/python"), "sisso_ref.py", f"{d}/X.npy", f"{d}/y.npy"], check=True, capture_output=True, text=True, timeout=600).stdout
    p = X.shape[1]; e = sp.sympify(out.strip().splitlines()[-1], locals={f"x{j + 1}": s for j, s in enumerate(SYM(p))} | dict(sqrt=sp.sqrt, log=sp.log, exp=sp.exp))
    return e, sp.lambdify(SYM(p), e, "numpy") and (lambda Xt, f=sp.lambdify(SYM(p), e, "numpy"): np.broadcast_to(f(*Xt.T), len(Xt)).astype(float))

METH = dict(sisso=m_sisso, autofeat=m_autofeat, operon=m_operon, bms=m_bms, pysr=m_pysr, sissopp=m_sissopp)
LABEL = dict(ours="ours (autofe / macro)", sisso="SISSO-style (ours)", autofeat="autofeat", operon="Operon", bms="BMS (Guimerà)", pysr="PySR", sissopp="SISSO++", tabpfn="TabPFN v2")

# ---------------------------------------------------------------- autofe truths: same keys / score as bench_autofe
def keyset(expr, truth, p):
    """{key: coef} of the expanded formula, in bench_autofe's key language (constants dropped)."""
    e = sp.expand(sp.expand_log(sp.sympify(expr), force=True)); out = {}; xs = SYM(p); ix = {s: j + 1 for j, s in enumerate(xs)}
    for m, c in e.as_coefficients_dict().items():
        if m == 1 or not m.free_symbols or c == 0: continue
        num, m = m.as_independent(*xs, as_Add=False); c = c * num  # e.g. E*exp(-0.7 x5)
        d = m.as_powers_dict(); k = str(m)
        if m in ix: k = f"x{ix[m]}"
        elif all(b in ix for b in d) and sorted(d.values()) == [1, 1]: k = "·".join(f"x{ix[b]}" for b in sorted(d, key=ix.get))
        elif all(b in ix for b in d) and sorted(d.values()) == [-1, 1]: k = "/".join(f"x{ix[b]}" for b in sorted(d, key=lambda b: -d[b]))
        elif isinstance(m, sp.exp) and len(m.args[0].free_symbols) == 1 and (lambda a, s: a.is_polynomial(s) and sp.degree(a, s) == 1)(m.args[0], *m.args[0].free_symbols): k = f"exp(c·x{ix[next(iter(m.args[0].free_symbols))]})"
        elif isinstance(m, sp.log) and m.args[0] in ix: k = f"ln x{ix[m.args[0]]}"
        if truth == "gravity" and d == {xs[0]: 1, xs[1]: 1, xs[2]: -2}: out |= {"ln x1": 1., "ln x2": 1., "ln x3": -2.}; continue
        out[k] = out.get(k, 0.) + float(c)
    return out

def run_fe(truth, methods, seeds=range(3)):
    import bench_autofe as B
    done = {(r["truth"], r["p"], r["N"], r["snr"], r["seed"], r["method"]) for f in glob.glob("results/fm_autofe*.jsonl") for r in load(f)}  # resume
    for p, N, snr, seed in itertools.product((5, 10), (200, 1000), (10, 2), seeds):
        X, y, Xt, ft, yt, fam, true = B.sim(truth, p, N, snr, seed)
        for m in methods:
            if (truth, p, N, snr, seed, m) in done: continue
            if m == "autofeat" and (p, N) == (10, 1000) and seed > 0: continue  # ~3 min per run
            if m == "bms" and (p, N, snr, seed) != (5, 200, 10, 0): continue
            t = time.time(); e, f = METH[m](X, y); secs = time.time() - t; ks = keyset(e, truth, p)
            r = B.score_run(list(ks), ks, f(Xt), true, ft, yt, fam)
            print(json.dumps(dict(truth=truth, p=p, N=N, snr=snr, seed=seed, method=m, secs=secs, expr=str(e)[:400], n_false=len(set(ks) - set(true["keys"])),
                                  **{k: v for k, v in r.items() if k != "cover"}), default=float), flush=True)

# ---------------------------------------------------------------- classic 40 equations: bench_classic criterion
def consts_err(expr, xs, Xg, fg):  # refit floats to the noiseless f (bench_classic.refit_sympy) + median rel. change of the floats
    from scipy.optimize import least_squares
    from bench_classic import close
    k = sorted(expr.atoms(sp.Float), key=str); cs = sp.symbols(f"k0:{len(k) + 1}"); g = sp.lambdify([cs, xs], expr.subs(dict(zip(k, cs))), "numpy")
    with np.errstate(all="ignore"):
        res = lambda z: np.broadcast_to(np.asarray(g(list(z) + [0], list(Xg.T)), float), fg.shape) - fg
        k0 = np.array([float(c) for c in k]); ok = len(k) > 0 and np.all(np.isfinite(res(k0)))
        z = least_squares(res, k0, method="lm", xtol=1e-15, ftol=1e-15, max_nfev=5000).x if ok else k0
        big = np.abs(z) > 1e-6 * np.abs(z).max() if ok else None  # constants refit to ~0 (spurious terms) are left out
        return close(res(z) + fg, fg), float(np.median(np.abs(k0 - z)[big] / np.abs(z)[big])) if ok else None

def job_classic(a):
    import bench_classic as BC
    m, name, lvl, seed = a; X, y, Xg, fg = BC.data(name, lvl, seed); t = time.time(); e, f = METH[m](X, y); secs = time.time() - t
    rec, ce = consts_err(e, SYM(X.shape[1]), Xg, fg)
    with np.errstate(all="ignore"): pr = f(Xg); r2 = float(1 - np.mean((pr - fg) ** 2) / np.var(fg)) if np.isfinite(pr).all() else float("nan")
    return json.dumps(dict(target=name, noise=lvl, seed=seed, method=m, secs=secs, recovered=rec, const_rel_err=ce, r2=r2, expr=str(e)[:400]))

def run_classic(methods):
    import bench_classic as BC, multiprocessing as mp
    done = {(r["method"], r["target"], r["noise"], r["seed"]) for r in load("results/fm_classic.jsonl")}  # resume
    jobs = [(m, n, l, s) for m in methods for s in range(3) for l in BC.LVL for n in BC.T if (m != "bms" or os.environ.get("BMS_FULL") or (l, s) == (.05, 0)) and (m, n, l, s) not in done]
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 2))) as pool:
        for line in pool.imap_unordered(job_classic, jobs): print(line, flush=True)

# ---------------------------------------------------------------- TabPFN: in-distribution vs extrapolation
def tabpfn(X, y):
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion  # v2 weights: not license-gated (v2.5+ need a Prior Labs token)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", ignore_pretraining_limits=True).fit(X, y); return m.predict

def boxes(lo, hi, n, rng, ext):  # train: lower 70% of each side; test: upper 30%
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); cut = lo + .7 * (hi - lo)
    return rng.uniform(*((cut, hi) if ext else (lo, cut)), (n, len(lo)))

def run_tab():
    import bench_classic as BC, bench_autofe as B, autofe as A, macro_eml as M
    r2 = lambda pr, f: float(1 - np.mean((pr - f) ** 2) / np.var(f)) if np.isfinite(pr).all() else float("nan")
    tasks = []
    for name, (_, fn, box) in BC.T.items():  # 5% noise, N = 300, seed 0
        lo, hi = np.array(box, float).T; rng = np.random.default_rng(0)
        X = boxes(lo, hi, 300, rng, False); Xi = boxes(lo, hi, 2000, rng, False); Xe = boxes(lo, hi, 2000, rng, True); f = fn(*X.T)
        tasks.append(("classic", name, X, f + .05 * np.sqrt(np.mean(f ** 2)) * rng.standard_normal(300), Xi, fn(*Xi.T), Xe, fn(*Xe.T), "macro"))
    for truth, seed in itertools.product(["linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "single-exp", "gravity"], (0, 1)):
        *_, true = B.sim(truth, 5, 1000, 10, seed); rng = np.random.default_rng(seed); lo, hi = np.full(5, .5), np.full(5, 3.)
        if truth == "gravity": lo[:3], hi[:3] = 1, (5, 5, 3)
        fn = lambda X: (lambda e: np.exp(e) if true["link"] == "log" else e)(true["a"] + sum(v * g(X) for v, g in zip(true["coef"].values(), true["feats"])))
        X = boxes(lo, hi, 1000, rng, False); Xi = boxes(lo, hi, 2000, rng, False); Xe = boxes(lo, hi, 2000, rng, True); f = fn(X)
        tasks.append(("autofe", f"{truth} s{seed}", X, f + f.std() / 10 * rng.standard_normal(len(f)), Xi, fn(Xi), Xe, fn(Xe), "autofe"))
    for bench, name, X, y, Xi, fi, Xe, fe, ours in tasks:
        fits = dict(tabpfn=lambda: tabpfn(X, y), sisso=lambda: m_sisso(X, y)[1], operon=lambda: m_operon(X, y)[1])
        fits["ours"] = (lambda: (lambda d: lambda Z: M.mean(d["cols"], d["z"], d["link"], Z))(M.posterior(X, y)[0])) if ours == "macro" else \
                       (lambda: (lambda m: lambda Z: A.predict(m, Z))(A.fit(X, y, "gaussian")["models"][0]))
        for m, fit in fits.items():
            t = time.time(); f = fit(); secs = time.time() - t
            with np.errstate(all="ignore"):
                print(json.dumps(dict(bench=bench, target=name, method=m, secs=secs, r2_in=r2(f(Xi), fi), r2_ext=r2(f(Xe), fe))), flush=True)

# ---------------------------------------------------------------- Chronos-Bolt vs our learned ODE
SYSTEMS = [("damped oscillator", ["x", "v"], ["v", "-4*x - 0.3*v"], [2., 0.], [-1., 3.], 10, {}),
           ("Lotka-Volterra", ["x", "y"], ["2/3*x - 4/3*x*y", "x*y - y"], [2., 1.], [.5, 1.5], 15, {}),
           ("logistic", ["x"], ["1.3*x - 0.13*x**2"], [.5], [15.], 8, {}),
           ("pendulum + Fourier unit", ["th", "w"], ["w", "-9.81*sin(th)"], [2., 0.], [2.6, 0.], 8, dict(fourier=True)),
           ("pendulum, no sin unit", ["th", "w"], ["w", "-9.81*sin(th)"], [2., 0.], [2.6, 0.], 8, {})]
HFRAC = (.02, .05, .1, .25, .5, 1.)  # horizons as fractions of the training span T

def run_ts(seeds=range(3), n=1000, noise=.01, npre=100):
    import torch, pde_ode as P
    from chronos import BaseChronosPipeline
    from scipy.signal import savgol_filter as sg
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu", torch_dtype=torch.float32)
    def chronos(C, H, s):  # C (m, d) noisy context; univariate per state; stride s; median, linearly interpolated back
        q, med = pipe.predict_quantiles(torch.tensor(C[::-1][::s][::-1].T.copy(), dtype=torch.float32), prediction_length=-(-H // s), quantile_levels=[.5])
        g = np.arange(1, med.shape[1] + 1) * s
        return np.stack([np.interp(np.arange(1, H + 1), np.r_[0, g], np.r_[C[-1, i], med[i].numpy()]) for i in range(C.shape[1])], 1)
    def errs(Pr, Zt, dt, T):
        return {str(h): P.rel(Pr[:max(1, int(round(h * T / dt)))], Zt[:max(1, int(round(h * T / dt)))]) for h in HFRAC}
    for (name, names, rhs, z0, z1, T, kw), seed in itertools.product(SYSTEMS, seeds):
        syms = sp.symbols(names, real=True); rhs_ = [sp.sympify(r, locals=dict(zip(names, syms))) for r in rhs]; Fn = sp.lambdify(syms, rhs_)
        truef = lambda z: np.array(Fn(*z), float); t = np.linspace(0, 2 * T, 2 * n - 1); dt = t[1]; rng = np.random.default_rng(seed)
        Z = P.simulate(truef, z0, t, 1e9); sd = Z[:n].std(0); Zn = Z + noise * sd * rng.standard_normal(Z.shape)
        Zs, dZ = sg(Zn[:n], 31, 3, axis=0)[15:-15:10], sg(Zn[:n], 31, 3, deriv=1, delta=dt, axis=0)[15:-15:10]
        t0 = time.time(); fl = [P.fit_eml(Zs, dZ[:, i], syms, P.true_terms(rhs_[i]), **kw) for i in range(len(names))]; fit_s = time.time() - t0
        f = lambda z: np.array([e["f"](np.asarray(z)[None])[0] for e in fl]); scale = np.abs(Z).max()
        Zt = Z[n:]; zT = sg(Zn[:n], 31, 3, axis=0)[-1]
        pred = dict(ours=P.simulate(f, zT, t[n - 1:], scale)[1:], persistence=np.tile(Zn[n - 1], (n - 1, 1)))
        for s in (1, 5): pred[f"chronos_s{s}"] = chronos(Zn[:n], n - 1, s)
        Y = P.simulate(truef, z1, t[:n], 1e9); Yn = Y + noise * sd * rng.standard_normal(Y.shape); Yt = Y[npre:]  # new IC
        newic = dict(ours=P.simulate(f, sg(Yn[:npre], 31, 3, axis=0)[-1], t[npre - 1:n], scale)[1:], persistence=np.tile(Yn[npre - 1], (n - npre, 1)))
        for s in (1, 5): newic[f"chronos_s{s}"] = chronos(Yn[:npre], n - npre, s)
        print(json.dumps(dict(system=name, seed=seed, eqs=[e["eq"] for e in fl], fit_secs=fit_s, T=T,
                              cont={k: errs(v, Zt, dt, T) for k, v in pred.items()}, newic={k: errs(v, Yt, dt, T) for k, v in newic.items()},
                              ex=dict(t=t[::5].tolist(), Z=Z[::5].tolist(), Zn=Zn[:n:5].tolist(), **{k: v[::5].tolist() for k, v in pred.items()}) if seed == 0 else None)), flush=True)

# ---------------------------------------------------------------- sparse linear regression at scale (bench_linreg)
LIN_BUDGET = int(os.environ.get("LIN_BUDGET", 120))  # wall seconds per fit for every search method (BMS, Operon, gplearn)
def lin_operon(X, y, seed):
    from pyoperon.sklearn import SymbolicRegressor
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,constant,variable", objectives=["r2", "length"], max_length=max(30, 4 * X.shape[1] // 10),
                          optimizer_iterations=10, max_evaluations=10 ** 9, max_time=LIN_BUDGET, n_threads=1, random_state=seed).fit(X, y)
    loc = {f"X{j + 1}": s for j, s in enumerate(SYM(X.shape[1]))}; return sp.sympify(o.get_model_string(o.model_, 8), locals=loc)

def lin_gplearn(X, y, seed):  # no time limit in gplearn: warm-start generations until the wall budget is used
    from gplearn.genetic import SymbolicRegressor
    g = SymbolicRegressor(population_size=500, generations=1, function_set=("add", "sub", "mul", "div"), parsimony_coefficient=.01, warm_start=True, random_state=seed)
    t0 = time.time(); k = 0
    while time.time() - t0 < LIN_BUDGET: k += 1; g.set_params(generations=k); g.fit(X, y)
    loc = {f"X{j}": s for j, s in enumerate(SYM(X.shape[1]))} | dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: a / b)
    return sp.sympify(str(g._program), locals=loc)

def lin_bms(X, y, seed):  # no Prior file exists for nv > 39: nv39/np39 prior used for all p (documented deviation)
    sys.path[:0] = [BMS_DIR, BMS_DIR + "/Prior"]; from bms import BMS, available_priors
    p = X.shape[1]; cols = [f"x{j + 1}" for j in range(p)]; pf = [q[3] for q in available_priors(BMS_DIR + "/Prior") if q[:2] == (39, 39)][0]
    b = BMS(pd.DataFrame(X, columns=cols), pd.Series(y), variables=cols, npar=10, prior_par=pf, seed=seed, quiet=True)
    b.sample(max_time=LIN_BUDGET, quiet=True); t = b.mdl_model; pv = list(t.par_values.values())[0]
    loc = {c: s for c, s in zip(cols, SYM(p))} | {k: sp.Float(v) for k, v in pv.items()} | dict(pow2=lambda a: a ** 2, pow3=lambda a: a ** 3, fac=lambda a: sp.gamma(a + 1))
    return sp.sympify(t.pr(show_pow=True), locals=loc)

def lin_coef(e, p):  # (beta_hat, gamma_hat, n_other): linear single-x_j terms; one product x_a*x_b (largest |coef|) as the interaction; rest = false positives
    xs = SYM(p); bh = np.zeros(p); pr = []; nl = 0
    for m, c in sp.expand(e).as_coefficients_dict().items():
        num, m = m.as_independent(*xs, as_Add=False)
        if not m.free_symbols: continue
        if m in xs: bh[xs.index(m)] += float(c * num)
        elif m.is_Mul and len(m.args) == 2 and all(a in xs for a in m.args): pr.append((xs.index(m.args[0]), xs.index(m.args[1]), float(c * num)))
        else: nl += 1
    pr.sort(key=lambda t: -abs(t[2])); return bh, (pr[0] if pr else None), nl + max(0, len(pr) - 1)

def susie(X, y, L=10, iters=200, V0=.2):
    """SuSiE (Wang et al. 2020) IBSS, short numpy port: L single-effect regressions on standardised X, prior effect variance V0*var(y) fixed,
    residual variance re-estimated. Returns (coef on the original scale, PIP). Simplification vs susieR: no prior-variance optimisation / purity filter."""
    N, p = X.shape; yc = y - y.mean(); sd = X.std(0); Z = (X - X.mean(0)) / sd; d = (Z ** 2).sum(0); V = V0 * yc.var(); s2 = yc.var()
    A, B = np.zeros((L, p)), np.zeros((L, p))
    for _ in range(iters):
        A0 = A.copy()
        for l in range(L):
            bh = Z.T @ (yc - Z @ (B.sum(0) - B[l])) / d; sh2 = s2 / d
            lbf = .5 * np.log(sh2 / (V + sh2)) + .5 * bh ** 2 * (1 / sh2 - 1 / (V + sh2)); A[l] = np.exp(lbf - lbf.max()); A[l] /= A[l].sum()
            B[l] = A[l] * bh / sh2 / (1 / sh2 + 1 / V)
        s2 = np.mean((yc - Z @ B.sum(0)) ** 2)
        if np.abs(A - A0).max() < 1e-5: break
    assert np.isfinite(B).all(); return B.sum(0) / sd, 1 - np.prod(1 - A, 0)

def susie_pairs(X, y):
    """SuSiE on [x_j, all x_a x_b] (no screening by y). Returns (beta_hat over x_j, interaction (a, b, coef) or None, # other selected products)."""
    N, p = X.shape; ia, ib = np.triu_indices(p, 1); M = np.c_[X, X[:, ia] * X[:, ib]]; coef, pip = susie(M, y, L=max(10, p // 10)); keep = pip > .5
    bh = np.where(keep[:p], coef[:p], 0.); sel = np.flatnonzero(keep[p:]); sel = sel[np.argsort(-np.abs(coef[p:][sel]))]
    return bh, (int(ia[sel[0]]), int(ib[sel[0]]), float(coef[p + sel[0]])) if len(sel) else None, max(0, len(sel) - 1)

def spike_slab(X, y, seed, warmup=300, samples=300):
    """Spike-and-slab BVS in NumPyro: z_j ~ Bernoulli(pi), w_j ~ N(0, 2^2), beta = z w, pi ~ Beta(1, p/5), sigma ~ HalfNormal(sd y);
    NUTS on (w, sigma, pi) + DiscreteHMCGibbs on z, 1 chain, `warmup` + `samples` iterations (the fixed budget). Support = PIP > .5."""
    import jax, numpyro, numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, DiscreteHMCGibbs
    N, p = X.shape; Xc, yc = X - X.mean(0), y - y.mean()
    def model(X, y):
        pi = numpyro.sample("pi", dist.Beta(1., p / 5.))
        with numpyro.plate("p", p):
            z = numpyro.sample("z", dist.Bernoulli(pi)); w = numpyro.sample("w", dist.Normal(0., 2.))
        sigma = numpyro.sample("sigma", dist.HalfNormal(float(yc.std())))
        with numpyro.plate("n", N): numpyro.sample("y", dist.Normal(X @ (z * w), sigma), obs=y)
    m = MCMC(DiscreteHMCGibbs(NUTS(model)), num_warmup=warmup, num_samples=samples, progress_bar=False); m.run(jax.random.PRNGKey(seed), Xc, yc)
    s = m.get_samples(); z, w = np.asarray(s["z"], float), np.asarray(s["w"]); pip = z.mean(0); assert np.isfinite(w).all()
    return np.where(pip > .5, (z * w).sum(0) / np.maximum(z.sum(0), 1), 0.), pip

def lasso_variants(m, X, y, seed):
    from sklearn.linear_model import LassoCV, Lasso, lasso_path
    cv = LassoCV(cv=5, n_jobs=1, random_state=seed).fit(X, y)
    if m == "lasso_1se":  # largest lambda within one SE of the CV minimum
        mse = cv.mse_path_.mean(1); se = cv.mse_path_.std(1) / np.sqrt(cv.mse_path_.shape[1]); i = mse.argmin()
        return Lasso(alpha=cv.alphas_[np.flatnonzero(mse <= mse[i] + se[i])[0]]).fit(X, y).coef_  # alphas_ is decreasing -> first hit = largest
    rng = np.random.default_rng(seed); grid = cv.alphas_[cv.alphas_ >= cv.alpha_][::3]  # lambdas >= lambda_CV only (smaller ones select everything); stability selection (Meinshausen-Buhlmann): 50 half-samples, threshold .6 on max-over-lambda frequency
    fr = np.mean([lasso_path(X[i] - X[i].mean(0), y[i] - y[i].mean(), alphas=grid)[1] != 0 for i in (rng.choice(len(y), len(y) // 2, replace=False) for _ in range(50))], 0).max(1)
    S = np.flatnonzero(fr >= .6); bh = np.zeros(X.shape[1])
    if len(S): bh[S] = np.linalg.lstsq(np.c_[np.ones(len(y)), X[:, S]], y, rcond=None)[0][1:]  # OLS refit on the stable set
    return bh

def job_lin(a):
    import bench_linreg as L; from sklearn.linear_model import LassoCV, ElasticNetCV
    m, reg, seed = a; X, y, Xt, yt, beta, gamma = L.sim(seed=seed, **L.REGIMES[reg]); p = X.shape[1]; t = time.time(); nl = 0; gh = None
    if m == "lasso": bh = LassoCV(cv=5, n_jobs=1, random_state=seed).fit(X, y).coef_
    elif m == "enet": bh = ElasticNetCV(l1_ratio=[.1, .5, .9, .99], cv=5, n_jobs=1, random_state=seed).fit(X, y).coef_
    elif m in ("lasso_1se", "lasso_stab"): bh = lasso_variants("lasso_1se" if m == "lasso_1se" else m, X, y, seed)
    elif m == "susie": bh, pip = susie(X, y, L=max(10, p // 10)); bh = np.where(pip > .5, bh, 0.)  # support = PIP > .5
    elif m == "susie_pairs": bh, gh, nl = susie_pairs(X, y)
    elif m == "ss": bh, pip = spike_slab(X, y, seed)
    elif m == "ols_oracle":  # oracle: true support (+ the true interaction feature)
        S = np.flatnonzero(beta); Z = lambda X: np.c_[np.ones(len(X)), X[:, S]] if gamma is None else np.c_[np.ones(len(X)), X[:, S], X[:, gamma[0]] * X[:, gamma[1]]]
        w = np.linalg.lstsq(Z(X), y, rcond=None)[0]; bh = np.zeros(p); bh[S] = w[1:1 + len(S)]; gh = None if gamma is None else (gamma[0], gamma[1], w[-1])
    else: e = dict(operon=lin_operon, gplearn=lin_gplearn, bms=lin_bms)[m](X, y, seed); bh, gh, nl = lin_coef(e, p)
    sc = L.score(beta, bh, gamma, gh); sc["interaction"] = None if sc["interaction"] is None else bool(sc["interaction"]); sc["fp"] += nl; sc["n_other_terms"] = nl
    pr = Xt @ bh + (0 if gh is None else gh[2] * Xt[:, gh[0]] * Xt[:, gh[1]]); pr += np.mean(y - X @ bh - (0 if gh is None else gh[2] * X[:, gh[0]] * X[:, gh[1]]))
    return json.dumps(dict(regime=reg, p=p, N=len(y), seed=seed, method=m, secs=time.time() - t, budget=LIN_BUDGET if m in ("operon", "gplearn", "bms") else None,
                           r2_test=float(1 - np.mean((yt - pr) ** 2) / np.var(yt)), **sc))

def run_lin(methods):
    import multiprocessing as mp, bench_linreg as L
    done = {(r["method"], r["regime"], r["seed"]) for r in load("results/fm_linreg.jsonl")}
    big = lambda g: L.REGIMES[g]["p"] >= 500 and L.REGIMES[g].get("N", 2000) > 50
    skip = lambda m, g: (m in ("susie_pairs", "ss") and big(g)) or (m == "susie_pairs" and L.REGIMES[g]["p"] >= 1000) or (m == "bms" and L.REGIMES[g]["p"] >= 1000)  # not run: pair matrix > 2 GB / too slow / BMS far over budget
    jobs = [(m, g, s) for m in methods for g in L.REGIMES for s in range(5) if (m, g, s) not in done and not skip(m, g)]
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 2))) as pool:
        for line in pool.imap_unordered(job_lin, jobs): print(line, flush=True)

# ---------------------------------------------------------------- tables and figure
load = lambda f: [json.loads(l) for l in open(f)] if os.path.exists(f) else []
def ours_fe():
    import re
    out = []
    for r in (json.loads(l) for f in glob.glob("results/autofe_*.jsonl") for l in open(f)):
        ks = [re.sub(r"\[c=.*\]$", "", t.split("·", 1)[1]) for t in r["ours"]["top"][r["ours"]["top"].index("(") + 1:-1].split(" + ")[1:]]
        out.append(dict(truth=r["truth"], p=r["p"], N=r["N"], snr=r["snr"], seed=r["seed"], method="ours", n_false=len(set(ks) - set(r["true"])), **r["ours"]))
    return out

FE_TRUTHS = ["lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "single-exp", "gravity", "control"]
def table():
    R = sum((load(f) for f in sorted(glob.glob("results/fm_autofe*.jsonl"))), []); cells = {(r["truth"], r["p"], r["N"], r["snr"], r["seed"]) for r in R}
    R += [r for r in ours_fe() if (r["truth"], r["p"], r["N"], r["snr"], r["seed"]) in cells]; ms = [m for m in ("ours", "sisso", "autofeat", "operon", "bms") if any(r["method"] == m for r in R)]
    print("## autofe truths: exact / any false special term / median held-out R^2 / median s (n runs)\n| truth | " + " | ".join(LABEL[m] for m in ms) + " |\n" + "|---" * (len(ms) + 1) + "|")
    for t in FE_TRUTHS + ["all"]:
        def cell(m):
            g = [r for r in R if r["method"] == m and (t == "all" or r["truth"] == t)]
            return f"{np.mean([r['exact'] for r in g]):.2f} / {np.mean([r['false_special'] for r in g]):.2f} / {np.nanmedian([r['r2'] for r in g]):.4f} / {np.median([r['secs'] for r in g]):.1f} ({len(g)})" if g else "–"
        print(f"| {t} | " + " | ".join(cell(m) for m in ms) + " |")
    for m in ms:
        g = [r for r in R if r["method"] == m]; print(f"{m}: mean # wrong terms {np.mean([r['n_false'] for r in g]):.2f}")
    C = load("results/fm_classic.jsonl"); C += [dict(r, method="ours") for r in load("results/classic_macro.jsonl")]
    for r in C:
        if r["method"] == "ours": r["const_rel_err"] = r.get("coef", {}).get("rel_err")
    ms = [m for m in ("ours", "sisso", "autofeat", "operon", "bms") if any(r["method"] == m for r in C)]
    print("\n## classic 40 equations: recovered / runs, median const. rel. err on recovered runs, median R^2, median s")
    for m in ms:
        g = [r for r in C if r["method"] == m]; ce = [r["const_rel_err"] for r in g if r["recovered"] and r.get("const_rel_err") is not None]
        sub = [r for r in g if (r["noise"], r["seed"]) == (.05, 0)]
        print(f"| {LABEL[m]} | {sum(r['recovered'] for r in g)}/{len(g)} | 5%,seed0: {sum(r['recovered'] for r in sub)}/{len(sub)} | {np.median(ce) if ce else float('nan'):.2g} | "
              f"{np.nanmedian([r.get('r2', np.nan) for r in g]):.4f} | {np.median([r['secs'] for r in g]):.1f} |")
    print("\nper equation (5% noise, seed 0):", {n: "".join(m[0] for m in ms if any(r["method"] == m and r["target"] == n and r["recovered"] and (r["noise"], r["seed"]) == (.05, 0) for r in C))
                                               for n in dict.fromkeys(r["target"] for r in C)})
    T = load("results/fm_tabpfn.jsonl")
    print("\n## TabPFN vs symbolic: median R^2 in-distribution / extrapolation; fraction with R^2_ext > 0.99")
    for b in ("classic", "autofe"):
        for m in ("ours", "tabpfn", "sisso", "operon"):
            g = [r for r in T if r["bench"] == b and r["method"] == m]
            if g: print(f"| {b} | {LABEL[m]} | {np.nanmedian([r['r2_in'] for r in g]):.4f} | {np.nanmedian([r['r2_ext'] for r in g]):.4f} | {np.mean([r['r2_ext'] > .99 for r in g]):.2f} | "
                        f"{np.mean([r['r2_in'] > .999 for r in g]):.2f} | {np.median([r['secs'] for r in g]):.1f} | {len(g)} |")
    S = load("results/fm_chronos.jsonl")
    print("\n## forecasting: median relative L2 over seeds at horizon (fraction of T)")
    for part in ("cont", "newic"):
        for s in dict.fromkeys(r["system"] for r in S):
            g = [r for r in S if r["system"] == s]
            print(f"| {part} | {s} | " + " | ".join(f"{m}: " + " ".join(f"{np.median([r[part][m][str(h)] for r in g]):.2g}" for h in HFRAC) for m in g[0][part]) + " |")
        print()

def lin_table():
    L = load("results/fm_linreg.jsonl"); ms = list(dict.fromkeys(r["method"] for r in L)); regs = list(dict.fromkeys(r["regime"] for r in L))
    print("## linreg: per regime, per method: exact-support runs / runs; mean FP; mean missed; interaction found; median test R^2  (budget %s s)" % LIN_BUDGET)
    print("| regime | " + " | ".join(ms) + " |\n" + "|---" * (len(ms) + 1) + "|")
    for g in regs:
        def cell(m):
            q = [r for r in L if r["regime"] == g and r["method"] == m]
            if not q: return "–"
            it = [r["interaction"] for r in q if r["interaction"] is not None]
            return f"{sum(r['fp'] == 0 and r['missed'] == 0 for r in q)}/{len(q)}, fp {np.mean([r['fp'] for r in q]):.1f}, miss {np.mean([r['missed'] for r in q]):.1f}" + (f", int {sum(it)}/{len(it)}" if it else "") + f", R2 {np.median([r['r2_test'] for r in q]):.3f}"
        print(f"| {g} | " + " | ".join(cell(m) for m in ms) + " |")

def recovery():
    """Per-equation recovered counts (classic_recovery.png layout: runs of 6 = 2 noise x 3 seeds; BMS only 1 run) -> csv + heatmap."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C = load("results/fm_classic.jsonl"); ms = ["sisso", "autofeat", "operon", "bms"]; names = list(dict.fromkeys(r["target"] for r in C))
    n = {m: [sum(r["recovered"] for r in C if r["method"] == m and r["target"] == t) for t in names] for m in ms}
    runs = {m: sum(r["method"] == m and r["target"] == names[0] for r in C) for m in ms}
    with open("results/fm_classic_recovery.csv", "w") as f:
        f.write("target," + ",".join(f"{m}(of {runs[m]})" for m in ms) + "\n")
        for i, t in enumerate(names): f.write(f'"{t}",' + ",".join(str(n[m][i]) for m in ms) + "\n")
    H = np.array([[n[m][i] / runs[m] for m in ms] for i in range(len(names))]); fig, ax = plt.subplots(figsize=(5.5, 13))
    im = ax.imshow(H, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j, m in enumerate(ms): ax.text(j, i, n[m][i], ha="center", va="center", fontsize=7, color="w" if H[i, j] > .6 else "k")
    ax.set_yticks(range(len(names)), names, fontsize=7); ax.set_xticks(range(len(ms)), [f"{LABEL[m]}\n{sum(n[m])}/{runs[m] * len(names)}" for m in ms], fontsize=7)
    ax.set_title("Exact recovery (runs of 6: 2 noise x 3 seeds; BMS: 1 run, 5% noise seed 0)", fontsize=8); fig.colorbar(im, shrink=.4, label="fraction recovered")
    fig.tight_layout(); fig.savefig("figures/baselines_fm_recovery.png", dpi=130)

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(15, 11)); ax = ax.ravel()
    R = sum((load(f) for f in sorted(glob.glob("results/fm_autofe*.jsonl"))), []); cells = {(r["truth"], r["p"], r["N"], r["snr"], r["seed"]) for r in R}
    R += [r for r in ours_fe() if (r["truth"], r["p"], r["N"], r["snr"], r["seed"]) in cells]
    C = load("results/fm_classic.jsonl") + [dict(r, method="ours") for r in load("results/classic_macro.jsonl")]
    ms = [m for m in ("ours", "sisso", "autofeat", "operon", "bms") if any(r["method"] == m for r in R + C)]
    groups = FE_TRUTHS + ["classic 40 eq."]; w = .8 / len(ms)
    for k, m in enumerate(ms):
        v = [np.mean([r["exact"] for r in R if r["method"] == m and r["truth"] == t] or [np.nan]) for t in FE_TRUTHS]
        v.append(np.mean([r["recovered"] for r in C if r["method"] == m] or [np.nan]))
        ax[0].bar(np.arange(len(groups)) + (k - (len(ms) - 1) / 2) * w, v, w, label=LABEL[m], color=(C4 + ["#999999"])[k])
    ax[0].set_xticks(range(len(groups)), groups, rotation=30, fontsize=8); ax[0].set(ylabel="exact structure recovery", ylim=(0, 1.05))
    ax[0].set_title("(a) recovery: autofe truths (3 seeds × p{5,10} × N{200,1000} × 2 SNR) and classic; BMS = subset", fontsize=9); ax[0].legend(fontsize=7, frameon=False)
    T = load("results/fm_tabpfn.jsonl"); cl = lambda v: np.clip(v, -1, 1)
    for k, (m, mk) in enumerate((("ours", "o"), ("tabpfn", "s"), ("operon", "^"), ("sisso", "v"))):
        g = [r for r in T if r["method"] == m]
        ax[1].scatter(cl([r["r2_in"] for r in g]), cl([r["r2_ext"] for r in g]), s=22, marker=mk, color=C4[k], alpha=.75, label=LABEL[m])
    ax[1].plot([-1, 1], [-1, 1], c="gray", lw=.6, ls=":"); ax[1].set(xlabel="R² in-distribution (clipped at −1)", ylabel="R² extrapolation (train lower 70% of box, test upper 30%)")
    ax[1].set_title("(b) every classic equation + autofe truth (p=5): TabPFN vs symbolic", fontsize=9); ax[1].legend(fontsize=7, frameon=False)
    S = load("results/fm_chronos.jsonl")
    for k, m in enumerate(("ours", "chronos_s1", "chronos_s5", "persistence")):
        for part, ls in (("cont", "-"), ("newic", "--")):
            if S: ax[2].plot(HFRAC, [np.median([r[part][m][str(h)] for r in S if "no sin" not in r["system"]]) for h in HFRAC], ls, marker="o", color=C4[k], label=f"{m} ({'continue' if part == 'cont' else 'new IC, 10% prefix'})")
    ax[2].set(xscale="log", yscale="log", xlabel="horizon / training span T", ylabel="relative L2 (median over 4 systems × 3 seeds)")
    ax[2].set_title("(c) forecast error vs horizon: Chronos-Bolt small vs our learned ODE", fontsize=9); ax[2].legend(fontsize=7, frameon=False)
    ex = [r for r in S if r["ex"] and r["system"] == "Lotka-Volterra"]
    if ex:
        e = ex[0]["ex"]; t = np.array(e["t"]); Z = np.array(e["Z"]); nc = len(e["Zn"]); tf = t[nc:]
        ax[3].plot(t[:nc], np.array(e["Zn"])[:, 0], ".", ms=2, color="#999999", label="noisy context (x)"); ax[3].plot(t, Z[:, 0], "k", lw=2.5, alpha=.35, label="truth")
        for k, m in enumerate(("ours", "chronos_s5")): ax[3].plot(tf, np.array(e[m])[:len(tf), 0], "--", color=C4[k], lw=1.6, label=m)
        ax[3].axvline(t[nc - 1], c="gray", lw=.8); ax[3].set(xlabel="t", ylabel="prey x", title=f"(d) Lotka-Volterra, seed 0; learned: {'; '.join(ex[0]['eqs'])}"[:110])
        ax[3].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig("figures/baselines_fm.png", dpi=120)

if __name__ == "__main__":
    c = sys.argv[1]
    if c in ("table", "plot", "recovery", "lin_table", "run_tab", "run_ts"): globals()[c]()
    elif c == "fe": run_fe(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else ["sisso", "autofeat", "operon", "bms"])
    elif c == "classic": run_classic(sys.argv[2].split(",") if len(sys.argv) > 2 else ["sisso", "autofeat", "operon"])
    elif c == "lin": run_lin(sys.argv[2].split(",") if len(sys.argv) > 2 else ["lasso", "enet", "ols_oracle", "operon", "gplearn", "bms", "susie", "lasso_1se", "lasso_stab"])
    elif c == "tab": run_tab()
    elif c == "ts": run_ts()
