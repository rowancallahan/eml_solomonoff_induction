"""Noise-level x noise-family sweep. usage: python sweep.py jobs > jobs.txt;  python sweep.py run DATA SNR FAM SEED METHOD  (writes results/sweep/<id>.json; xargs -P4 runs them).
Data: bench_linreg regimes + 8 bench_odd truths. mean function mu(x) from the generator (noiseless); noise added here. snr = std(mu)/sd for the Normal-like families.
 normal | het1 (sd ~ 1+|mu|) | het2 (sd ~ |mu|) | t3 (unit variance) | lognormal: y = exp(f + eps), f = standardised mu, eps ~ N(0, 1/snr^2) | poisson: y ~ Pois(exp(log m0 + .5 f)), m0 = {2:1, 5:4, 10:12, 50:40}[snr].
v2 = graph-v2 fbadc8b (v2new/) with the standing domain rule; ss / susie / lasso from baselines_fm.py on y (on log y for lognormal; on y for poisson, plus PoissonRegressor(alpha=1) on all inputs).
Score: linreg = exactly the true leaf inputs (+ the true product root for *_int, v2 only) and no other roots; odd = BU.check on the noiseless train box (v2 only).
test R2 vs the noiseless test mean (lognormal: median exp(f)); odd: test = extrapolation box. dev = mean Poisson deviance on a noisy test draw."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, itertools, numpy as np
V2 = os.environ.get("V2DIR", "v2new"); sys.path.insert(0, V2)  # V2DIR=v2new_7f6ec0d: graph-v2 7f6ec0d (the one-line crash fix); rows get v2dir
import bench_linreg as BL, bench_odd as BO, bench_unified as BU, graph_eml as G, baselines_fm as FM
DATA = ["p100", "p100_int", "p500_n50", "p500_n50_int"] + list(BO.TRUTHS); SNRS = (2, 5, 10, 50); FAMS = ("normal", "het1", "het2", "t3", "lognormal", "poisson"); M0 = {2: 1, 5: 4, 10: 12, 50: 40}

def base(data, seed):  # X, Xt, mu(X), mu(Xt), Xg, mu(Xg), beta, gamma
    if data in BL.REGIMES:
        X, _, Xt, _, beta, gamma = BL.sim(seed=seed, **BL.REGIMES[data]); f = lambda X: 1 + X @ beta + (gamma[2] * X[:, gamma[0]] * X[:, gamma[1]] if gamma else 0)
        return X, Xt, f(X), f(Xt), None, None, beta, gamma
    D = BO.sim(data, seed); f = BO.TRUTHS[data][0]; return D["X"], D["Xe"], f(D["X"]), D["fe"], D["Xg"], D["fg"], None, None

def make(data, snr, fam, seed):  # -> X, y, Xt, yt (noisy test draw), target mean on test, target on Xg, beta, gamma, coefficient scale
    X, Xt, mu, mut, Xg, mug, beta, gamma = base(data, seed); rng = np.random.default_rng([seed, snr, FAMS.index(fam), 7]); m, s = mu.mean(), mu.std(); sd0 = s / snr; z = lambda v: (v - m) / s
    if fam in ("lognormal", "poisson"):
        L = (lambda v: z(v)) if fam == "lognormal" else (lambda v: np.log(M0[snr]) + .5 * z(v)); T = np.exp
        draw = lambda v: np.exp(z(v) + rng.standard_normal(len(v)) / snr) if fam == "lognormal" else rng.poisson(np.exp(L(v))).astype(float)
        sc = 1 / s if fam == "lognormal" else .5 / s
    else:
        w = lambda v: {"normal": np.ones(len(v)), "het1": (1 + np.abs(v)) / np.sqrt(np.mean((1 + np.abs(mu)) ** 2)), "het2": np.abs(v) / np.sqrt(np.mean(mu ** 2)), "t3": np.ones(len(v))}[fam]
        e = lambda n: rng.standard_t(3, n) / np.sqrt(3) if fam == "t3" else rng.standard_normal(n)
        draw = lambda v: v + sd0 * w(v) * e(len(v)); L = lambda v: v; T = lambda v: v; sc = 1.
    return X, draw(mu), Xt, draw(mut), T(L(mut)), None if mug is None else T(L(mug)), beta, gamma, sc

def run(data, snr, fam, seed, m):
    X, y, Xt, yt, tgt, tg, beta, gamma, sc = make(data, snr, fam, seed); N, p = X.shape; t = time.time(); out = dict(data=data, snr=snr, fam=fam, seed=seed, method=m); hw = bh = None; ok = None; chosen = None; other = 0
    if m == "v2":
        noise = "poisson" if (y >= 0).all() and (y == np.round(y)).all() else "normal"; r = BU.fit(X, y, noise, chains=2, seed=seed)[1]; st, mm = r["st"], r["m"]; chosen = r["noise"]; K = len(st.trees); pr = BU.pred(st, Xt); out["nsel"] = K
        if beta is not None:
            bh, se = np.zeros(p), np.zeros(p); _, _, J = mm.fit(st.top, st.trees, st.v[1 + K:]); rr = mm.res(st.top, mm.design(st.trees, st.v[1 + K:]) @ st.v[:1 + K]); s_ = np.sqrt(np.diag(np.linalg.pinv(J.T @ J)) * (rr @ rr) / max(mm.N - len(st.v), 1)); gh = None
            for k, e in enumerate(st.trees):
                if e[0] == "x": bh[e[1]], se[e[1]] = st.v[1 + k], s_[1 + k]
                elif e[0] == "mul" and e[1][0] == e[2][0] == "x" and gh is None: gh = (e[1][1], e[2][1])
                else: other += 1
            ok = bool(set(np.flatnonzero(bh)) == set(np.flatnonzero(beta)) and other == 0 and (gh is None if gamma is None else gh is not None and set(gh) == set(gamma[:2])))
            if chosen == {"normal": "normal", "lognormal": "lognormal"}.get(fam): hw = 1.645 * se
        else: ok = bool(BU.check(r, base(data, seed)[4], tg, 1e-6)[0])
    else:
        yf = np.log(y) if fam == "lognormal" else y; Xf = X
        if m == "ss": bh, _ = FM.spike_slab(X, yf, seed)
        if m == "susie": bh, pip = FM.susie(X, yf, L=max(10, p // 10)); bh = np.where(pip > .5, bh, 0.)
        if m == "lasso":
            from sklearn.linear_model import LassoCV; bh = LassoCV(cv=5, n_jobs=1, random_state=seed).fit(X, yf).coef_
        if m == "pois":
            from sklearn.linear_model import PoissonRegressor; pm = PoissonRegressor(alpha=1., max_iter=1000).fit(X, y); pr = pm.predict(Xt); out["nsel"] = int((pm.coef_ != 0).sum())
        else: pr = Xt @ bh + np.mean(yf - X @ bh); pr = np.exp(pr) if fam == "lognormal" else pr; out["nsel"] = int((bh != 0).sum())
        if m != "pois" and beta is not None and gamma is None: ok = bool(set(np.flatnonzero(bh)) == set(np.flatnonzero(beta)))
    if beta is not None and bh is not None:
        T = set(np.flatnonzero(beta)); S = set(np.flatnonzero(bh)); out |= dict(fp=len(S - T) + other, tp=len(S & T), k=len(T))
        if hw is not None: out["cov"] = [bool(abs(bh[j] - sc * beta[j]) <= hw[j]) for j in T & S]
    out |= dict(exact=ok, chosen=chosen, r2=float(1 - np.mean((pr - tgt) ** 2) / np.var(tgt)), secs=time.time() - t)
    if fam == "poisson": q = np.maximum(pr, 1e-3); out["dev"] = float(np.mean(2 * (np.where(yt > 0, yt * np.log(np.maximum(yt, 1e-12) / q), 0) - (yt - q))))
    return out

if __name__ == "__main__":
    if sys.argv[1] == "jobs":
        for sd, d, s, f in itertools.product(range(int(sys.argv[2])), DATA, SNRS, FAMS):  # seed-major: a partial run covers every cell once
            for m in ("v2", "ss", "susie", "lasso") + (("pois",) if f == "poisson" else ()): print(d, s, f, sd, m)
    else:
        d, s, f, sd, m = sys.argv[2:]; fn = ("results/sweep/" if V2 == "v2new" else "results/sweep_7f6ec0d/") + "".join(c if c.isalnum() else "_" for c in f"{d}_{s}_{f}_{sd}_{m}") + ".json"
        if not os.path.exists(fn): json.dump(run(d, int(s), f, int(sd), m) | dict(v2dir=V2), open(fn, "w"), default=lambda o: o.item())
