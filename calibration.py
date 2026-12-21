"""Calibration harness (success criterion 3): coverage of 90% / 95% intervals for constants, predictions and structure probability.
usage: python calibration.py const|linear|struct|nuts|report        (results/calib_*.jsonl, figures/calibration.png, notes/calibration.md)
Needs graph_eml.py bench_unified.py (git checkout origin/graph-model -- ...) and linreg_mcmc.py bench_linreg.py (origin/graph-linear).
Everything is in z-space: z = y (Normal noise) or ln y (LogNormal noise); data are simulated with the model's own noise term.
Posterior given a structure z = a + sum_k b_k root_k(x; th) + sigma eps, as in graph_eml.Graph.lev: flat a, Zellner g-prior on b,
Jeffreys sigma, all collapsed; flat th. Methods (intervals for every a, b_k, th_j and for predictions):
  laplace   old pipeline: NLS + Gauss-Newton covariance, plug-in sigma, normal quantiles
  coded     what bench_unified.sanity / linreg_mcmc report for b: g/(1+g) * OLS with the OLS sd (g = N)
  gN_lap    the model's posterior (g = N) by Laplace;   gN_mcmc  the same by exact independence-MH samples
  ref_mcmc  g -> infinity (reference posterior: flat b), exact samples   <- the proposed fix
  gp, bootols  prediction baselines (sklearn GP with ARD RBF + white noise; pairs-bootstrap linear OLS)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, numpy as np
from scipy import stats
from scipy.optimize import least_squares
from multiprocessing import Pool
import warnings; warnings.simplefilter("ignore", RuntimeWarning); np.seterr(all="ignore")
N, NT, LVL, NREP, NBASE, QS = 300, 20, (.01, .05), 200, 100, (.90, .95)
C = lambda *r: np.stack(np.broadcast_arrays(*r), -2)
e, ln, cos = np.exp, np.log, np.cos
CASES = {  # name: (noise family, roots(x columns, th columns) -> (K, n), th, a, b, box)   (bench_classic equations, graph-model output form)
    "kinetic m v^2/2": ("gaussian", lambda x, t: C(x[0] * x[1] ** 2), [], 0., [.5], [(.5, 3)] * 2),
    "potential m g h": ("gaussian", lambda x, t: C(x[0] * x[1]), [], 0., [9.81], [(.5, 3)] * 2),
    "sin x": ("gaussian", lambda x, t: C(np.sin(x[0])), [], 0., [1.], [(.5, 3)]),
    "pendulum 2pi sqrt(L/g)": ("gaussian", lambda x, t: C(np.sqrt(x[0] / x[1])), [], 0., [2 * np.pi], [(.5, 3), (5, 15)]),
    "x^2 + y^2": ("gaussian", lambda x, t: C(x[0] ** 2, x[1] ** 2), [], 0., [1., 1.], [(.5, 3)] * 2),
    "Lineweaver-Burk 0.25/S + 0.5": ("gaussian", lambda x, t: C(1 / x[0]), [], .5, [.25], [(.1, 5)]),
    "Henderson-Hasselbalch": ("gaussian", lambda x, t: C(ln(x[0] / x[1])), [], 4.76, [1 / ln(10)], [(.1, 2)] * 2),
    "gravity (lognormal)": ("lognormal", lambda x, t: C(ln(x[0] * x[1] / x[2] ** 2)), [], ln(6.674), [1.], [(1, 5), (1, 5), (1, 3)]),
    "allometric 3.4 M^0.75 (lognormal)": ("lognormal", lambda x, t: C(ln(x[0])), [], ln(3.4), [.75], [(.5, 50)]),
    "Q10 (lognormal)": ("lognormal", lambda x, t: C(x[0]), [], ln(2) - 2 * ln(2.3), [ln(2.3) / 10], [(5, 35)]),
    "Michaelis-Menten 2 S/(0.5 + S)": ("gaussian", lambda x, t: C(x[0] / (t[0] + x[0])), [.5], 0., [2.], [(.05, 5)]),
    "Hill n=2 1.5 S^2/(1 + S^2)": ("gaussian", lambda x, t: C(x[0] ** 2 / (t[0] + x[0] ** 2)), [1.], 0., [1.5], [(.1, 4)]),
    "Monod 0.8 S/(2 + S)": ("gaussian", lambda x, t: C(x[0] / (t[0] + x[0])), [2.], 0., [.8], [(.1, 10)]),
    "Arrhenius 5 exp(-4/T)": ("gaussian", lambda x, t: C(e(t[0] / x[0])), [-4.], 0., [5.], [(1, 5)]),
    "Gompertz 5 exp(-3 exp(-0.5 t))": ("gaussian", lambda x, t: C(e(t[0] * e(t[1] * x[0]))), [-3., -.5], 0., [5.], [(0, 10)]),
    "logistic 10/(1 + 9 exp(-0.8 t))": ("gaussian", lambda x, t: C(1 / (1 + t[0] * e(t[1] * x[0]))), [9., -.8], 0., [10.], [(0, 10)]),
    "oscillator A cos(1.5 t)": ("gaussian", lambda x, t: C(x[0] * cos(t[0] * x[1])), [1.5], 0., [1.], [(1, 3), (0, 6)]),
    "damped exp(-0.3 t) cos(2 t)": ("gaussian", lambda x, t: C(e(t[0] * x[0]) * cos(t[1] * x[0])), [-.3, 2.], 0., [1.], [(0, 10)]),
    "Bateman 5(exp(-0.2 t) - exp(-1.5 t))": ("gaussian", lambda x, t: C(e(t[0] * x[0]), e(t[1] * x[0])), [-.2, -1.5], 0., [5., -5.], [(.1, 15)]),
    "Gaussian exp(-x^2/2)": ("gaussian", lambda x, t: C(e(t[0] * x[0] ** 2)), [-.5], 0., [1.], [(.1, 3)]),
    "Stefan-Boltzmann 5.67 A T^4": ("gaussian", lambda x, t: C(x[0] * x[1] ** t[0]), [4.], 0., [5.67], [(1, 3), (.5, 2)]),
    "Haldane 2 S/(0.5 + S + S^2/3)": ("gaussian", lambda x, t: C(x[0] / (t[0] + x[0] + t[1] * x[0] ** 2)), [.5, 1 / 3], 0., [2.], [(.05, 8)]),
}
def roots(name, X, th): return CASES[name][1](list(X.T), [th[..., j, None] for j in range(th.shape[-1])])
def truth(name): _, _, th, a, b, _ = CASES[name]; return np.r_[a, b, th], len(b), len(th)
def eta(name, X, P, K): return P[0] + P[1:1 + K] @ roots(name, X, P[1 + K:])

def gen(name, lvl, seed, n=N):
    """Train (X, z), sigma, and two test sets (in the box; extrapolated: every input in [hi, hi + (hi - lo)/2]) as (X, mean, new z)."""
    fam, box = CASES[name][0], CASES[name][5]; P, K, q = truth(name); rng = np.random.default_rng([seed, int(1000 * lvl), list(CASES).index(name)])
    lo, hi = np.array(box, float).T; X = rng.uniform(lo, hi, (n, len(box))); f = eta(name, X, P, K)
    sig = lvl * (np.sqrt(np.mean(f ** 2)) if fam == "gaussian" else 1.); z = f + sig * rng.standard_normal(n)
    tests = [(Xt, eta(name, Xt, P, K), eta(name, Xt, P, K) + sig * rng.standard_normal(NT)) for Xt in (rng.uniform(lo, hi, (NT, len(lo))), rng.uniform(hi, hi + (hi - lo) / 2, (NT, len(lo))))]
    assert np.isfinite(z).all() and all(np.isfinite(t[1]).all() for t in tests); return X, z, sig, tests

def lin(F, z, g, q=0):
    """Collapsed output layer for roots F (..., K, n): b | y ~ t_dof(m, s2 V), a = zbar - Fm b + N(0, sigma^2 / n).  g = inf: flat b."""
    n, K = F.shape[-1], F.shape[-2]; Fm = F.mean(-1); Fc = F - Fm[..., None]; zc = z - z.mean()
    A = np.linalg.inv(Fc @ np.swapaxes(Fc, -1, -2)); c = Fc @ zc; bh = (A @ c[..., None])[..., 0]; R = (c * bh).sum(-1)
    sh, dof = (g / (1 + g), n - 1) if np.isfinite(g) else (1., n - 1 - K - q)
    return sh * bh, sh * A, (zc @ zc - sh * R) / dof, dof, Fm

def nls(name, X, z):  # mode of the collapsed posterior over th (the same for every g): variable projection from the true th
    P, K, q = truth(name)
    def res(th):
        F = roots(name, X, th)
        if not np.isfinite(F).all(): return np.full(len(z), 1e6)
        D = np.c_[np.ones(len(z)), F.T]; return z - D @ np.linalg.lstsq(D, z, rcond=None)[0]
    return least_squares(res, P[1 + K:], method="lm", xtol=1e-12, ftol=1e-12).x if q else P[1 + K:]

def jac(name, X, b, th):  # d mean / d (a, b, th)
    h = 1e-6 * (1 + np.abs(th)); E = np.eye(len(th))
    return np.c_[np.ones(len(X)), roots(name, X, th).T, np.array([b @ (roots(name, X, th + h[j] * E[j]) - roots(name, X, th - h[j] * E[j])) / (2 * h[j]) for j in range(len(th))]).reshape(len(th), len(X)).T]

def laplace(name, X, z, th, g, tests, tq):
    """Gaussian / t approximation at the mode. -> centre P, covariance, intervals par (Q, P, 2), pred (set, mean|new, Q, NT, 2)."""
    m, V, s2, dof, Fm = lin(roots(name, X, th), z, g, len(th)); P = np.r_[z.mean() - Fm @ m, m, th]; J = jac(name, X, m, th)
    Cv = s2 * np.linalg.inv(J.T @ J); zq = [stats.t.ppf(.5 + Q / 2, dof) if tq else stats.norm.ppf(.5 + Q / 2) for Q in QS]; sd = np.sqrt(np.diag(Cv))
    par = np.array([np.c_[P - k * sd, P + k * sd] for k in zq]); pred = []
    for Xt, _, _ in tests:
        Jt = jac(name, Xt, m, th); mu = eta(name, Xt, P, len(m)); vm = ((Jt @ Cv) * Jt).sum(1)
        pred.append([[np.c_[mu - k * np.sqrt(v), mu + k * np.sqrt(v)] for k in zq] for v in (vm, vm + s2)])
    return P, Cv, par, np.array(pred)

def mcmc(name, X, z, th, Cth, g, tests, rng, S=4000, keep=1000, nu=4):
    """Exact samples of the collapsed posterior: independence MH over th (t_4 proposal at the mode, 1.3 x Laplace scale), then
    sigma^2, b, a drawn from their closed-form conditionals. -> par, pred (as laplace), acceptance rate."""
    n, q = len(z), len(th); T = np.tile(th, (keep, 1)); acc = 1.
    if q:
        L = np.linalg.cholesky(1.69 * Cth); T = th + rng.standard_normal((S, q)) @ L.T / np.sqrt(rng.chisquare(nu, S) / nu)[:, None]; T[0] = th
        F = roots(name, X, T); ok = np.isfinite(F).all((-1, -2)); F[~ok] = roots(name, X, th); _, _, s2, dof, _ = lin(F, z, g, q)
        d = (T - th) @ np.linalg.inv(L).T; lw = np.where(ok & (s2 > 0), -dof / 2 * np.log(s2), -np.inf) + (nu + q) / 2 * np.log1p((d * d).sum(1) / nu)
        i, idx, u = 0, [], np.log(rng.random(S))
        for j in range(S):
            if u[j] < lw[j] - lw[i]: i = j
            idx.append(i)
        idx = np.array(idx[S - 3 * keep::3]); T = T[idx]; acc = len(set(idx)) / keep
    F = roots(name, X, T) if q else np.tile(roots(name, X, th), (keep, 1, 1)); m, V, s2, dof, Fm = lin(F, z, g, q); K = F.shape[1]
    sg = np.sqrt(dof * s2 / rng.chisquare(dof, keep)); b = m + sg[:, None] * (np.linalg.cholesky(V) @ rng.standard_normal((keep, K, 1)))[..., 0]
    a = z.mean() - (Fm * b).sum(1) + sg / np.sqrt(n) * rng.standard_normal(keep); Ps = np.c_[a, b, T]; pq = [50 - 50 * Q for Q in QS]
    iv = lambda s: np.array([np.percentile(s, [p, 100 - p], 0).T for p in pq]); pred = []
    for Xt, _, _ in tests:
        mu = a[:, None] + (b[:, :, None] * (roots(name, Xt, T) if q else roots(name, Xt, th))).sum(1); pred.append([iv(mu), iv(mu + sg[:, None] * rng.standard_normal(mu.shape))])
    return iv(Ps), np.array(pred), acc

def baselines(X, z, tests, rng, B=200):
    from sklearn.gaussian_process import GaussianProcessRegressor as GP, kernels as k
    mu, sd = X.mean(0), X.std(0); gp = GP(k.ConstantKernel(1.) * k.RBF(np.ones(X.shape[1]), (1e-2, 1e3)) + k.WhiteKernel(.01, (1e-8, 1e1)), normalize_y=True, random_state=0).fit((X - mu) / sd, z)
    s2 = gp.kernel_.k2.noise_level * z.var(); D = np.c_[np.ones(len(z)), X]; n = len(z); zq = [stats.norm.ppf(.5 + Q / 2) for Q in QS]; out = {"gp": [], "bootols": []}
    bs = [(lambda i: (lambda c: (c, z[i] - D[i] @ c))(np.linalg.lstsq(D[i], z[i], rcond=None)[0]))(rng.integers(n, size=n)) for _ in range(B)]
    for Xt, _, _ in tests:
        m, s = gp.predict((Xt - mu) / sd, return_std=True); out["gp"].append([[np.c_[m - q_ * v, m + q_ * v] for q_ in zq] for v in (np.sqrt(np.maximum(s ** 2 - s2, 0)), s)])
        Mb = np.array([np.c_[np.ones(NT), Xt] @ c for c, _ in bs]); Yb = Mb + np.array([rng.choice(r, NT) for _, r in bs])
        out["bootols"].append([[np.percentile(S_, [50 - 50 * Q, 50 + 50 * Q], 0).T for Q in QS] for S_ in (Mb, Yb)])
    return {m: np.array(v) for m, v in out.items()}

def one(name, lvl, r):
    X, z, sig, tests = gen(name, lvl, r); P0, K, q = truth(name); rng = np.random.default_rng([r, 7]); th = nls(name, X, z); o = {}
    P, Cv, par, pred = laplace(name, X, z, th, np.inf, tests, False); o["laplace"] = (par, pred)
    sh = N / (1 + N); cd = np.full_like(par, np.nan); cd[:, 1:1 + K] = sh * P[1:1 + K, None] + np.sqrt(sh) * (par[:, 1:1 + K] - P[1:1 + K, None]); o["coded"] = (cd, np.full_like(pred, np.nan))
    _, CN, parN, predN = laplace(name, X, z, th, N, tests, True); o["gN_lap"] = (parN, predN)
    for m, g, Cth in (("gN_mcmc", N, CN), ("ref_mcmc", np.inf, Cv)):
        *o[m], acc = mcmc(name, X, z, th, Cth[1 + K:, 1 + K:], g, tests, rng); assert acc > .1 or q == 0, (name, lvl, r, m, acc)
    if r == 0 and q == 0: assert np.allclose(o["ref_mcmc"][0], o["laplace"][0], atol=.15 * np.diff(par[0]).max()), name  # exact sampler = classical t interval
    if r < NBASE: o.update({m: (np.full_like(par, np.nan), v) for m, v in baselines(X, z, tests, rng).items()})
    cov = lambda iv, t: ((iv[..., 0] <= t) & (t <= iv[..., 1])).astype(float) + 0 * iv[..., 0]  # nan stays nan
    return dict(est=P, sig=sig, m={m: dict(par=cov(pa, P0), below=(P0 < pa[0, :, 0]) + 0 * pa[0, :, 0], w=pa[0, :, 1] - pa[0, :, 0],
                pred=[[np.nanmean(cov(pr[s, t], tests[s][1 + t]), -1) for t in (0, 1)] for s in (0, 1)],
                pw=[[np.median(pr[s, t, 0, :, 1] - pr[s, t, 0, :, 0]) for t in (0, 1)] for s in (0, 1)]) for m, (pa, pr) in o.items()})

def cond(args):
    name, lvl = args; R = [one(name, lvl, r) for r in range(NREP)]; P0, K, q = truth(name); rows = []
    sdn = np.std([r["est"] for r in R], 0); names = ["a"] + [f"b{k + 1}" for k in range(K)] + [f"th{j + 1}" for j in range(q)]
    for m in R[0]["m"]:
        S = [r["m"][m] for r in R if m in r["m"]]; A = lambda k: np.array([s[k] for s in S]); par, pred = A("par"), A("pred")
        for j, nm in enumerate(names):
            if np.isfinite(par[0, 0, j]):
                rows.append(dict(kind="par", case=name, fam=CASES[name][0], lvl=lvl, method=m, par=nm, type="a" if j == 0 else "b" if j <= K else "th", n=len(S), c90=par[:, 0, j].mean(), c95=par[:, 1, j].mean(),
                                 below90=A("below")[:, j].mean(), width_ratio=float(np.median(A("w")[:, j]) / (2 * 1.645 * sdn[j]))))
        if np.isfinite(pred).all():
            for s, sn in enumerate(("in", "extrap")):
                for t, tn in enumerate(("mean", "new")):
                    rows.append(dict(kind="pred", case=name, fam=CASES[name][0], lvl=lvl, method=m, set=sn, target=tn, n=len(S), c90=pred[:, s, t, 0].mean(), c95=pred[:, s, t, 1].mean(),
                                     width=float(np.median(A("pw")[:, s, t])), width_vs_oracle=float(np.median(A("pw")[:, s, t]) / (2 * 1.645 * R[0]["sig"]))))
    return rows

def const():
    with Pool(4) as pool, open("results/calib_const.jsonl", "w") as f:
        for rows in pool.imap(cond, [(c, l) for c in CASES for l in LVL]):
            for r in rows: f.write(json.dumps(r) + "\n")
            f.flush(); print(rows[0]["case"], rows[0]["lvl"], {r["method"]: round(np.mean([x["c90"] for x in rows if x["kind"] == "par" and x["method"] == r["method"]]), 3) for r in rows if r["kind"] == "par"}, flush=True)


# ---------------------------------------------------------------- sparse linear regimes (bench_linreg + a weak-signal regime)
LIN = {"p=100 (N=2000, SNR 10)": (100, 600, 200, "bbp"), "p=500": (500, 600, 100, "bbp"), "p=1000": (1000, 1200, 100, "bbp"), "weak p=100 (N=200, |beta| in .1-.5, sd 1)": (100, 2000, 200, "bbp"),
       "weak, BB(1,1) support prior": (100, 2000, 200, "bb"), "weak, Poisson(1) support prior (graph default)": (100, 2000, 200, "poisson"),
       "weak, BB(1,1) + local empirical-Bayes g": (100, 2000, 200, "bb+eb")}
def simlin(reg, seed):
    import bench_linreg as B
    if not reg.startswith("weak"): return B.sim(LIN[reg][0], seed)
    rng = np.random.default_rng([seed, 99]); beta = np.zeros(100); beta[rng.choice(100, 5, replace=False)] = rng.uniform(.1, .5, 5) * rng.choice([-1, 1], 5)
    X, Xt = rng.standard_normal((200, 100)), rng.standard_normal((2000, 100)); return X, 1 + X @ beta + rng.standard_normal(200), Xt, 1 + Xt @ beta + rng.standard_normal(2000), beta

def linone(args):
    """Intervals for all p coefficients and for predictions. sel_*: conditional on the median-probability support (excluded coefficients
    are a point mass at 0); bma_*: mixture over the supports visited by the sampler (one exact draw per chain state)."""
    from linreg_mcmc import Lin
    reg, seed = args; p, T, _, prior = LIN[reg]; X, y, Xt, yt, beta = simlin(reg, seed); n = len(y); rng = np.random.default_rng([seed, 5]); t0 = time.time()
    geb = lambda R, K, yy: np.maximum(R / K / ((yy - R) / (n - 1 - K)) - 1, 1e-9)  # local empirical Bayes: g maximising the evidence of each support
    class LinEB(Lin):
        def lev(s, R, K): g = geb(R, K, s.yy); return s.c0 + (n - 1 - K) / 2 * np.log1p(g) - (n - 1) / 2 * np.log1p(g * (1 - R / s.yy))
    eb = prior.endswith("+eb"); Ss = [tuple(S) for S in (LinEB if eb else Lin)(X, y, prior.split("+")[0], seed=seed).run(T)[0][T // 2:]]; secs = time.time() - t0; pip = np.zeros(p)
    for S in Ss: pip[list(S)] += 1 / len(Ss)
    Xt = Xt[:50]; sig = np.std(y - 1 - X @ beta)  # noise sd (realised)
    tests = [(Xt, 1 + Xt @ beta, 1 + Xt @ beta + sig * rng.standard_normal(50)), (3 * Xt, 1 + 3 * Xt @ beta, 1 + 3 * Xt @ beta + sig * rng.standard_normal(50))]
    def draws(S, g, k):  # k exact draws of (coefficient vector, intercept, sigma) given support S
        S = list(S); m, V, s2, dof, Fm = lin(X[:, S].T, y, np.inf)
        if g == n and eb: g = geb((y - y.mean()) @ (y - y.mean()) - s2 * dof, len(S), (y - y.mean()) @ (y - y.mean()))
        m, V, s2, dof, Fm = lin(X[:, S].T, y, g); sg = np.sqrt(dof * s2 / rng.chisquare(dof, k)); b = np.zeros((k, p))
        b[:, S] = m + sg[:, None] * (rng.standard_normal((k, len(S))) @ np.linalg.cholesky(V).T); return b, y.mean() - b[:, S] @ Fm + sg / np.sqrt(n) * rng.standard_normal(k), sg
    sel = tuple(np.flatnonzero(pip > .5)); uniq = {S: Ss.count(S) for S in set(Ss)}; top = max(uniq, key=uniq.get); o = {}
    for m, g, sup in (("sel_gN", n, {sel: 1000}), ("sel_ref", np.inf, {sel: 1000}), ("bma_gN", n, uniq), ("bma_ref", np.inf, uniq)):
        b, a, sg = [np.concatenate(v) for v in zip(*[draws(S, g, k) for S, k in sup.items()])]
        o[m] = (b, [[a[:, None] + b @ Xs.T, a[:, None] + b @ Xs.T + sg[:, None] * rng.standard_normal((len(a), 50))] for Xs, _, _ in tests])
    S = list(sel); m, V, s2, dof, _ = lin(X[:, S].T, y, np.inf); bc = np.zeros((2, p)); bc[:, S] = n / (n + 1) * m + np.array([[-1], [1]]) * 1.645 * np.sqrt(n / (n + 1) * s2 * np.diag(V))
    D = np.c_[np.ones(n), X]; Di = np.linalg.inv(D.T @ D); co = Di @ D.T @ y; so = np.sqrt(((y - D @ co) ** 2).sum() / (n - p - 1)); tq = stats.t.ppf(.95, n - p - 1)  # full OLS baseline (classical t intervals)
    nz = beta != 0; cv = lambda lo, hi, t: (lo <= t) & (t <= hi); row = dict(reg=reg, seed=seed, secs=secs, mass_top=uniq[top] / len(Ss), exact=set(top) == set(np.flatnonzero(nz)),
        sel_exact=set(sel) == set(np.flatnonzero(nz)), pip_bins=np.histogram(pip, np.linspace(0, 1, 11))[0].tolist(), pip_true=np.histogram(pip[nz], np.linspace(0, 1, 11))[0].tolist(), m={})
    for m, (b, pr) in o.items():
        lo, hi = np.percentile(b, [5, 95], 0); c = cv(lo, hi, beta)
        row["m"][m] = dict(nz=c[nz].mean(), zero=c[~nz].mean(), w=float(np.median((hi - lo)[nz])), pred=[[float(cv(*np.percentile(s, [5, 95], 0), ts[1 + t]).mean()) for t, s in enumerate(ps)] for ps, ts in zip(pr, tests)],
                           pw=[[float(np.median(np.diff(np.percentile(s, [5, 95], 0), axis=0))) / (2 * 1.645 * sig) for s in ps] for ps in pr])
    c = cv(bc[0], bc[1], beta); row["m"]["sel_coded"] = dict(nz=c[nz].mean(), zero=c[~nz].mean(), w=float(np.median((bc[1] - bc[0])[nz])))
    sdb = so * np.sqrt(np.diag(Di))[1:]; c = cv(co[1:] - tq * sdb, co[1:] + tq * sdb, beta); pr, pw = [], []
    for Xs, f, yn in tests:
        Ds = np.c_[np.ones(50), Xs]; v = ((Ds @ Di) * Ds).sum(1); mu = Ds @ co; pr.append([float(cv(mu - tq * so * np.sqrt(u), mu + tq * so * np.sqrt(u), t).mean()) for u, t in ((v, f), (1 + v, yn))])
        pw.append([float(np.median(2 * tq * so * np.sqrt(u))) / (2 * 1.645 * sig) for u in (v, 1 + v)])
    row["m"]["full_ols"] = dict(nz=c[nz].mean(), zero=c[~nz].mean(), w=float(np.median(2 * tq * sdb[nz])), pred=pr, pw=pw); return row

def linear(*regs):  # no arguments: all regimes (rewrites the file); with regime names: append those
    with Pool(4) as pool, open("results/calib_linear.jsonl", "a" if regs else "w") as f:
        for r in pool.imap(linone, [(reg, s) for reg in (regs or LIN) for s in range(LIN[reg][2])], chunksize=1): f.write(json.dumps(r, default=float) + "\n"); f.flush()

# ---------------------------------------------------------------- structure search: mass vs recovery, MAP vs structure-averaged predictions
STRUCT = ("kinetic m v^2/2", "sin x", "pendulum 2pi sqrt(L/g)", "x^2 + y^2", "Hill n=2 1.5 S^2/(1 + S^2)", "Henderson-Hasselbalch 4.76 + log10(A/HA)")
def structone(args):
    """One full graph-model run (bench_unified.fit, Normal noise) on a fresh dataset: reported mass, recovery, and 90% predictive intervals
    from the MAP structure (g = N and reference posterior) and from the mixture of the top-6 structures (weights = fit's own scores)."""
    import bench_unified as U, bench_classic as BC, graph_eml as G
    name, lvl, seed = args; X, y, Xg, fg = BC.data(name, lvl, seed + 100); n = len(y); rng = np.random.default_rng([seed, 3]); cap = {}; run0 = G.run
    def run(*a, **k): cap["out"] = run0(*a, **k); return cap["out"]
    G.run = run; t0 = time.time(); at = U.atoms(X, y); r = U.fit(X, y, at, fams=("gaussian",)); secs = time.time() - t0; G.run = run0; ok, _ = U.check(r, Xg, fg, 1e-6); g = r["g"]
    lo, hi = np.array(BC.T[name][2], float).T; sig = lvl * np.sqrt(np.mean(BC.f_of(name, X) ** 2)); Xe = rng.uniform(hi, hi + (hi - lo) / 2, (NT, len(lo)))
    tests = [(Xs, BC.f_of(name, Xs), BC.f_of(name, Xs) + sig * rng.standard_normal(NT)) for Xs in (Xg[:NT], Xe)]; best = {}
    for d in sorted(cap["out"][0].values(), key=lambda d: -d["lm"]):
        if d["key"] not in best and len(best) < 6: best[d["key"]] = d
    comp = {}
    for k, d in best.items():  # each structure: constants refit (as fit does), then the conditional posterior by Laplace (pinv: redundant constants allowed)
        F, th0, _, _ = U.evaluator(g, d["state"], at); g.set(d["state"]); prior = d["lm"] - g.LL; th, sc = th0, d["lm"]
        if len(th0):
            t1, c, mu = U.lsfit(F, X, y, th0)
            if mu is not None and np.isfinite(mu).all():
                s1 = g.lev(g.yy - np.sum((y - mu) ** 2), len(d["state"][2])) + prior - len(th0) / 2 * np.log(n)
                if s1 > sc: th, sc = t1, s1
        def J(Xs, b):
            h = 1e-6 * (1 + np.abs(th)); E = np.eye(len(th)); return np.c_[np.ones(len(Xs)), F(Xs, th).T, np.array([b @ (F(Xs, th + h[j] * E[j]) - F(Xs, th - h[j] * E[j])) / (2 * h[j]) for j in range(len(th))]).reshape(len(th), len(Xs)).T]
        comp[k] = (sc, {})
        for gn, gg in (("gN", n), ("ref", np.inf)):
            m, V, s2, dof, Fm = lin(F(X, th), y, gg, len(th)); Cv = s2 * np.linalg.pinv((lambda A: A.T @ A)(J(X, m))); a = y.mean() - Fm @ m
            comp[k][1][gn] = [(a + m @ F(Xs, th), ((J(Xs, m) @ Cv) * J(Xs, m)).sum(1), s2) for Xs, _, _ in tests]
    w = np.exp(np.array([c[0] for c in comp.values()]) - max(c[0] for c in comp.values())); w /= w.sum(); cnt = rng.multinomial(3000, w); kmap = max(comp, key=lambda k: comp[k][0])
    def cover(parts, s, t):  # parts: [(component, draws)]: mixture quantiles; non-finite components (domain errors off the box) never cover
        S = np.concatenate([mu + np.sqrt(v + t * s2) * rng.standard_normal((k, NT)) for (mu, v, s2), k in parts if k]); lo_, hi_ = np.nanpercentile(S, [5, 95], 0)
        return float(((lo_ <= tests[s][1 + t]) & (tests[s][1 + t] <= hi_)).mean()), float(np.nanmedian(hi_ - lo_) / (2 * 1.645 * sig))
    res = {m: [[cover(parts(s), s, t) for t in (0, 1)] for s in (0, 1)] for m, parts in (("map_gN", lambda s: [(comp[kmap][1]["gN"][s], 3000)]), ("map_ref", lambda s: [(comp[kmap][1]["ref"][s], 3000)]),
           ("bma_ref", lambda s: [(c[1]["ref"][s], k) for c, k in zip(comp.values(), cnt)]))}
    return dict(target=name, noise=lvl, seed=seed, key=r["key"], mass=r["mass"], recovered=ok, chains_agree=r["chains_agree"], secs=secs, n_graphs=r["n_graphs"], w_top=float(w.max()), pred=res)

def struct(n=50):
    with Pool(4) as pool, open("results/calib_struct.jsonl", "w") as f:
        for r in pool.imap_unordered(structone, [(t, l, s) for s in range(int(n)) for t in STRUCT for l in LVL], chunksize=1): f.write(json.dumps(r, default=float) + "\n"); f.flush()

# ---------------------------------------------------------------- the earlier NUTS posterior (macro_eml.coef_posterior), re-measured
def nuts(n=50):
    """Same model as macro_eml.coef_posterior: N(0, 1e3 (1 + |estimate|)) priors on every constant, sigma ~ HalfNormal(sd y), 500 + 1000 NUTS steps."""
    import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, init_to_value
    jax.config.update("jax_enable_x64", True); f = open("results/calib_nuts.jsonl", "w")
    for name in ("Michaelis-Menten 2 S/(0.5 + S)", "Gompertz 5 exp(-3 exp(-0.5 t))", "oscillator A cos(1.5 t)", "Haldane 2 S/(0.5 + S + S^2/3)"):
        P0, K, q = truth(name)
        def model(X, z, Ph, C_, e_, cos_):
            d = numpyro.sample("d", dist.Normal(-Ph, 1e3 * (1 + jnp.abs(Ph))).to_event(1)); P = Ph + d  # P ~ N(0, 1e3 (1 + |Ph|)), started at Ph
            globals().update(C=C_, e=e_, cos=cos_); mu = P[0] + P[1:1 + K] @ roots(name, X, P[1 + K:]); s = numpyro.sample("s", dist.HalfNormal(jnp.std(z)))
            with numpyro.plate("n", len(z)): numpyro.sample("z", dist.Normal(mu, s), obs=z)
        jC = lambda *r: jnp.stack(jnp.broadcast_arrays(*r), -2); np_ = (C, e, cos)
        mc = MCMC(NUTS(model, init_strategy=init_to_value(values=dict(d=jnp.zeros(len(P0))))), num_warmup=500, num_samples=1000, progress_bar=False)
        for lvl in LVL:
            cov = []
            for r in range(int(n)):
                X, z, sig, tests = gen(name, lvl, r); Ph = laplace(name, X, z, nls(name, X, z), np.inf, tests, False)[0]
                mc.run(jax.random.PRNGKey(r), jnp.asarray(X), jnp.asarray(z), jnp.asarray(Ph), jC, jnp.exp, jnp.cos); globals().update(C=np_[0], e=np_[1], cos=np_[2])
                sm = Ph + np.asarray(mc.get_samples()["d"]); ivs = [np.percentile(sm, [50 - 50 * Q, 50 + 50 * Q], 0) for Q in QS]; cov.append([(iv[0] <= P0) & (P0 <= iv[1]) for iv in ivs])
            row = dict(case=name, lvl=lvl, n=int(n), c90=np.mean(cov, 0)[0].tolist(), c95=np.mean(cov, 0)[1].tolist()); f.write(json.dumps(row) + "\n"); f.flush(); print(row, flush=True)


# ---------------------------------------------------------------- diagnosis: g and sigma, as a function of SNR and N (structures without inner constants)
def fixone(args):
    """Coverage of the output coefficients b under: coded (g/(1+g) OLS, OLS sd), gN (exact g = N posterior), zs (Zellner-Siow: g ~ InvGamma(1/2, n/2),
    a proper prior, so structure evidence stays defined), ref (g = inf, t quantiles), plug (g = inf, plug-in sigma, normal quantiles = old Laplace)."""
    n, lvl = args; lin0 = [c for c in CASES if not CASES[c][2]]; acc = {}
    for name in lin0:
        P0, K, _ = truth(name); b0 = P0[1:1 + K]
        for r in range(NREP):
            X, z, sig, _ = gen(name, lvl, r, n); F = roots(name, X, P0[1 + K:]); rng = np.random.default_rng([r, 11]); iv = {}
            m, V, s2, dof, _ = lin(F, z, np.inf); sd = np.sqrt(s2 * np.diag(V)); sh = n / (n + 1); zc = z - z.mean(); R = zc @ zc - s2 * dof
            iv["ref"] = [(m - stats.t.ppf(.5 + Q / 2, dof) * sd, m + stats.t.ppf(.5 + Q / 2, dof) * sd) for Q in QS]
            iv["plug"] = [(m - stats.norm.ppf(.5 + Q / 2) * sd, m + stats.norm.ppf(.5 + Q / 2) * sd) for Q in QS]
            iv["coded"] = [(sh * m - stats.norm.ppf(.5 + Q / 2) * np.sqrt(sh) * sd, sh * m + stats.norm.ppf(.5 + Q / 2) * np.sqrt(sh) * sd) for Q in QS]
            mN, VN, sN, dN, _ = lin(F, z, n); sdN = np.sqrt(sN * np.diag(VN)); iv["gN"] = [(mN - stats.t.ppf(.5 + Q / 2, dN) * sdN, mN + stats.t.ppf(.5 + Q / 2, dN) * sdN) for Q in QS]
            lg = np.linspace(np.log(n) - 8, np.log(n) + 30, 4000); g = np.exp(lg)  # p(g | y) on a log grid
            lp = (n - 1 - K) / 2 * np.log1p(g) - (n - 1) / 2 * np.log1p(g * (1 - R / (zc @ zc))) - .5 * lg - n / (2 * g); gs = rng.choice(g, 2000, p=np.exp(lp - lp.max()) / np.exp(lp - lp.max()).sum())
            shs = gs / (1 + gs); sg = np.sqrt((zc @ zc - shs * R) / rng.chisquare(n - 1, 2000)); bs = shs[:, None] * m + (sg * np.sqrt(shs))[:, None] * (rng.standard_normal((2000, K)) @ np.linalg.cholesky(V).T)
            iv["zs"] = [tuple(np.percentile(bs, [50 - 50 * Q, 50 + 50 * Q], 0)) for Q in QS]
            for k, v in iv.items(): acc.setdefault(k, []).append([np.mean((lo <= b0) & (b0 <= hi)) for lo, hi in v] + [np.mean((v[0][1] - v[0][0]) / (2 * stats.t.ppf(.95, dof) * sd))])
    return [dict(n=n, lvl=lvl, method=k, c90=float(np.mean(v, 0)[0]), c95=float(np.mean(v, 0)[1]), width_vs_ref=float(np.mean(v, 0)[2]), sets=len(v)) for k, v in acc.items()]

def fix():
    with Pool(4) as pool, open("results/calib_fix.jsonl", "w") as f:
        for rows in pool.imap(fixone, [(N, l) for l in (.002, .005, .01, .02, .05, .1, .2, .5)] + [(n, .05) for n in (10, 20, 50, 100)]):
            for r in rows: f.write(json.dumps(r) + "\n"); print(r, flush=True)


# ---------------------------------------------------------------- report: markdown tables (stdout) + figures/calibration.png
def massrows():
    """(source, reported top-structure probability, recovered) from every results file with a 'mass' field + the new runs."""
    import subprocess, glob
    out = [("new graph runs", r["mass"], r["recovered"]) for r in map(json.loads, open("results/calib_struct.jsonl"))]
    out += [("linear MCMC (modal support)", r["mass_top"], r["exact"]) for r in map(json.loads, open("results/calib_linear.jsonl")) if LIN[r["reg"]][3] == "bbp"]
    for su in ("sanity", "classic", "wide", "autofe", "single", "ode"):
        for l in subprocess.run(["git", "show", f"origin/graph-model:results/unified_{su}.jsonl"], capture_output=True, text=True, check=True).stdout.splitlines():
            r = json.loads(l); out.append((f"graph-model unified_{su}", r["mass"], r["recovered"] if "recovered" in r else r["passed"]))
    for fn in sorted(glob.glob("results/classic_*.jsonl") + glob.glob("results/complex_*.jsonl")):
        out += [("older pipelines (macro / wide / complex)", r["mass"], r["recovered"] if "recovered" in r else r["exact"]) for r in map(json.loads, open(fn)) if r.get("mass") is not None]
    return out

def report():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from collections import defaultdict as dd
    L = lambda fn: [json.loads(l) for l in open(fn)]; C, F, LI, ST, NU = L("results/calib_const.jsonl"), L("results/calib_fix.jsonl"), L("results/calib_linear.jsonl"), L("results/calib_struct.jsonl"), L("results/calib_nuts.jsonl")
    f3 = lambda x: f"{x:.3f}"; f2 = lambda x: f"{x:.2f}"; T = lambda h, rows: print("\n| " + " | ".join(map(str, h)) + " |\n|" + "---|" * len(h) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows))
    par, pred = [r for r in C if r["kind"] == "par"], [r for r in C if r["kind"] == "pred"]; MS = ("laplace", "coded", "gN_lap", "gN_mcmc", "ref_mcmc")
    print("## 1. Constants, fixed structure (22 equations x 200 datasets per noise level; mean coverage over parameters)")
    def cell(m, lvl, typ=None, case=None):
        v = [r for r in par if r["method"] == m and r["lvl"] == lvl and (typ is None or r["type"] in typ) and (case is None or r["case"] == case)]
        return f"{np.mean([r['c90'] for r in v]):.3f} / {np.mean([r['c95'] for r in v]):.3f} ({len(v)}; w {np.median([r['width_ratio'] for r in v]):.2f})" if v else "-"
    T(["method (90% / 95% coverage; (n parameters; interval width / sampling-sd width))"] + [f"{n} @ {int(100 * l)}%" for l in LVL for n in ("coefficients a, b", "inner constants th")],
      [[m] + [cell(m, l, t) for l in LVL for t in ("ab", "th")] for m in MS])
    T(["equation (90% coverage, all constants)"] + [f"{m} {int(100 * l)}%" for l in LVL for m in ("laplace", "coded", "gN_mcmc", "ref_mcmc")],
      [[c] + [cell(m, l, None, c).split(" /")[0] for l in LVL for m in ("laplace", "coded", "gN_mcmc", "ref_mcmc")] for c in CASES])
    sk = [(r["case"], r["par"], r["lvl"], r["c90"], r["below90"], r2["c90"]) for r in par for r2 in par if r["method"] == "laplace" and r2["method"] == "ref_mcmc" and (r["case"], r["par"], r["lvl"]) == (r2["case"], r2["par"], r2["lvl"]) and r["type"] == "th"]
    T(["inner constants with the most one-sided Laplace misses", "noise", "laplace c90", "missed below / above", "ref_mcmc c90"], [[f"{c}: {p}", l, f3(a), f"{b:.3f} / {1 - a - b:.3f}", f3(d)] for c, p, l, a, b, d in sorted(sk, key=lambda t: -abs(2 * t[4] - (1 - t[3])))[:6]])
    print("\n## 2. Predictions, fixed structure (20 held-out points per dataset; extrap = every input beyond the box by up to half its width)")
    def pc(m, l, s, t): v = [r for r in pred if (r["method"], r["lvl"], r["set"], r["target"]) == (m, l, s, t)]; return f"{np.mean([r['c90'] for r in v]):.3f} / {np.mean([r['c95'] for r in v]):.3f} (w {np.median([r['width_vs_oracle'] for r in v]):.2f})"
    for t, tn in (("new", "new observation y*; w = median 90% width / oracle width 2 x 1.645 sigma"), ("mean", "noiseless f(x*); w in units of the oracle noise width")):
        T([f"method ({tn})"] + [f"{s} @ {int(100 * l)}%" for l in LVL for s in ("in", "extrap")], [[m] + [pc(m, l, s, t) for l in LVL for s in ("in", "extrap")] for m in ("laplace", "gN_lap", "gN_mcmc", "ref_mcmc", "gp", "bootols")])
    print("\n## 3. Sparse linear regimes (90% intervals; nz = true non-zero coefficients, zero = true zeros)")
    for reg in LIN:
        R = [r for r in LI if r["reg"] == reg]; A = lambda m, k: np.mean([r["m"][m][k] for r in R], 0)
        T([f"{reg}: {len(R)} datasets, exact support (median-prob) {np.mean([r['sel_exact'] for r in R]):.2f}", "coef nz", "coef zero", "width nz", "pred y* in", "pred y* extrap (3x)", "pred f in", "pred f extrap", "width y* in / oracle"],
          [[m, f3(A(m, "nz")), f3(A(m, "zero")), f3(A(m, "w"))] + ([f3(A(m, "pred")[0, 1]), f3(A(m, "pred")[1, 1]), f3(A(m, "pred")[0, 0]), f3(A(m, "pred")[1, 0]), f2(A(m, "pw")[0, 1])] if "pred" in R[0]["m"][m] else ["-"] * 5) for m in R[0]["m"]])
    pip = lambda reg, k: np.sum([r[k] for r in LI if r["reg"] == reg], 0)
    T(["inclusion probability bin: fraction truly non-zero (n)"] + [f"{i / 10:.1f}-{(i + 1) / 10:.1f}" for i in range(10)], [[reg] + [f"{a / b:.2f} ({b})" if b else "-" for a, b in zip(pip(reg, "pip_true"), pip(reg, "pip_bins"))] for reg in list(LIN)[3:]])
    print("\n## 4. Structure probability: reported mass of the top structure vs empirical recovery")
    MR = massrows(); bins = [0, .5, .8, .95, 1.0001]; src = sorted({m[0] for m in MR}); rel = {}
    for s in src:
        v = np.array([(m[1], m[2]) for m in MR if m[0] == s], float); rel[s] = [(v[(v[:, 0] >= lo) & (v[:, 0] < hi)]) for lo, hi in zip(bins, bins[1:])]
    T(["source (n; mean reported mass -> recovery rate)"] + ["mass < .5", ".5 - .8", ".8 - .95", "> .95", "all"], [[f"{s} ({sum(len(b) for b in rel[s])})"] + [f"{b[:, 0].mean():.2f} -> {b[:, 1].mean():.2f} ({len(b)})" if len(b) else "-" for b in rel[s] + [np.concatenate(rel[s])]] for s in src])
    T(["new graph runs: target", "noise", "n", "mean mass", "recovered", "chains agree"], [[t, l, len(v), f2(np.mean([r["mass"] for r in v])), f2(np.mean([r["recovered"] for r in v])), f2(np.mean([r["chains_agree"] for r in v]))]
      for t in STRUCT for l in LVL for v in [[r for r in ST if r["target"] == t and r["noise"] == l]] if v])
    print("\n## 5. Predictions after structure search (new graph runs; 90% intervals; coverage of y* / f +- se over datasets, width of y* interval / oracle)"); se = lambda v: f"{np.mean(v):.3f} +- {np.std(v) / np.sqrt(len(v)):.3f}"
    for nm, sel in (("all runs", lambda r: True), ("recovered", lambda r: r["recovered"]), ("not recovered", lambda r: not r["recovered"])):
        R = [r for r in ST if sel(r)]
        if R: T([f"{nm} ({len(R)})", "in: y*", "in: f", "in: width", "extrap: y*", "extrap: f", "extrap: width (median)"], [[m] + [x for s in (0, 1) for x in (se([r["pred"][m][s][1][0] for r in R]), se([r["pred"][m][s][0][0] for r in R]), f2(np.nanmedian([r["pred"][m][s][1][1] for r in R])))] for m in ("map_gN", "map_ref", "bma_ref")])
    print("\n## 6. The earlier NUTS posterior, re-measured (50 datasets per row; parameters a, b, th)")
    T(["equation", "noise", "90% coverage per parameter", "95%", "mean 90%"], [[r["case"], r["lvl"], " ".join(map(f2, r["c90"])), " ".join(map(f2, r["c95"])), f3(np.mean(r["c90"]))] for r in NU])
    print("\n## 7. Diagnosis: g and sigma (10 structures without inner constants x 200 datasets; 90% / 95% coverage of b; width / reference width)")
    for hd, key, rows in (("noise level (N = 300)", "lvl", [r for r in F if r["n"] == N]), ("N (noise 5%)", "n", [r for r in F if r["n"] != N] + [r for r in F if r["n"] == N and r["lvl"] == .05])):
        ks = sorted({r[key] for r in rows}); T([hd] + ks, [[m] + [next(f"{r['c90']:.3f} / {r['c95']:.3f} (w {r['width_vs_ref']:.2f})" for r in rows if r["method"] == m and r[key] == k) for k in ks] for m in ("coded", "gN", "plug", "zs", "ref")])
    # figure (palette: dataviz reference slots 1-6, fixed per method; marker shape = secondary encoding)
    ST_ = {"gN_mcmc": ("#257de0", "o", "model posterior, g = N"), "coded": ("#f47230", "s", "reported: g/(1+g) OLS, OLS sd"), "ref_mcmc": ("#00b894", "D", "fix: g = inf / Zellner-Siow"), "laplace": ("#f2a600", "^", "old Laplace"),
           "gp": ("#ee7fac", "v", "GP baseline"), "bootols": ("#008a17", "P", "bootstrap OLS baseline")}; ST_["gN"], ST_["ref"], ST_["zs"] = ST_["gN_mcmc"], ("#00b894", "D", "g = inf (reference posterior)"), ("#6a4ce2", "X", "Zellner-Siow prior on g")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.edgecolor": "#999999", "text.color": "#191919", "axes.labelcolor": "#191919"})
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2)); a = ax[0, 0]; a.plot([.85, 1], [.85, 1], color="#999999", lw=1, zorder=1)
    for m in ("gN_mcmc", "coded", "ref_mcmc", "laplace"):
        for l, fill in zip(LVL, (False, True)):
            v = [r for r in par if r["method"] == m and r["lvl"] == l]; c, mk, lab = ST_[m]
            a.plot([.9, .95], [np.mean([r["c90"] for r in v]), np.mean([r["c95"] for r in v])], color=c, marker=mk, ms=8, lw=2, mfc=c if fill else "white", mec=c, label=f"{lab}, {int(100 * l)}% noise", zorder=3, clip_on=False)
    a.set(xlabel="nominal coverage", ylabel="empirical coverage", title="Constants, fixed structure (22 equations x 200 datasets)", xticks=[.9, .95], xlim=(.88, .97), ylim=(0, 1.02)); a.legend(fontsize=7, frameon=False, loc="lower right", ncol=1)
    a = ax[0, 1]; a.axhline(.9, color="#999999", lw=1)
    for m in ("gN", "coded", "ref", "zs"):
        v = sorted([r for r in F if r["n"] == N and r["method"] == m], key=lambda r: r["lvl"]); c, mk, lab = ST_[m]; a.plot([100 * r["lvl"] for r in v], [r["c90"] for r in v], color=c, marker=mk, ms=7, lw=2, mec="white", mew=1, label=lab)
    a.set(xscale="log", xlabel="noise level, % of rms f (N = 300)", ylabel="coverage of 90% intervals (coefficients b)", title="Why: fixed g = N at high signal-to-noise", ylim=(0, 1.02)); a.legend(fontsize=7, frameon=False, loc="lower right")
    a = ax[1, 0]; a.plot([0, 1], [0, 1], color="#999999", lw=1)
    for s, c, mk in (("graph-model unified", "#257de0", "o"), ("new graph runs", "#f47230", "s"), ("linear MCMC", "#00b894", "D"), ("older pipelines", "#f2a600", "^")):  # unified suites pooled
        v = np.array([(m[1], m[2]) for m in MR if m[0].startswith(s)], float); b = [v[(v[:, 0] >= lo) & (v[:, 0] < hi)] for lo, hi in zip(bins, bins[1:])]
        a.plot([x[:, 0].mean() for x in b], [x[:, 1].mean() for x in b], color=c, marker=mk, ms=7, lw=2, mec="white", mew=1, label=f"{s} ({len(v)} runs)")
    a.set(xlabel="reported probability of the top structure (bin mean)", ylabel="empirical recovery rate", title="Structure probability (mass bins <.5, .5-.8, .8-.95, >.95)", xlim=(0, 1.02), ylim=(-.02, 1.02)); a.legend(fontsize=7, frameon=False, loc="lower right")
    a = ax[1, 1]; a.axhline(.9, color="#999999", lw=1); xs = {("in", .01): 0, ("in", .05): 1, ("extrap", .01): 2, ("extrap", .05): 3}
    for i, m in enumerate(("gN_mcmc", "ref_mcmc", "laplace", "gp", "bootols")):
        c, mk, lab = ST_[m]; a.plot([x + (i - 2) * .12 for x in xs.values()], [np.mean([r["c90"] for r in pred if (r["method"], r["set"], r["lvl"], r["target"]) == (m, s, l, "new")]) for s, l in xs], color=c, marker=mk, ms=8, lw=0, mec="white", mew=1, label=lab)
    a.set(xticks=range(4), xticklabels=["in box, 1%", "in box, 5%", "extrapolated, 1%", "extrapolated, 5%"], ylabel="coverage of 90% predictive intervals (y*)", title="Predictions, fixed structure", ylim=(0, 1.02)); a.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig("figures/calibration.png", dpi=150)

if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
