"""Stress test: perturb bench_linreg.sim data one way at a time, run 5 methods. usage: python stress.py > results/stress.jsonl
Truth support = the 5 large inputs (sim's beta != 0); coverage = 90% interval contains the true coefficient, over true inputs the method selected.
test R2 is against the perturbed-noise test response (no outliers in the test set; lognormal: against the lognormal test y)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, itertools, numpy as np
from multiprocessing import get_context
import bench_linreg as BL, bench_unified as BU, graph_eml as G, baselines_fm as FM
import importlib.util as iu
def load_lin():  # graph-linear's unedited linreg_mcmc.py needs ITS graph_eml.Graph: import it with that module temporarily installed as graph_eml
    v2 = sys.modules["graph_eml"]; sp = iu.spec_from_file_location("graph_eml", "lin/graph_eml.py"); g = iu.module_from_spec(sp); sys.modules["graph_eml"] = g; sp.loader.exec_module(g)
    sp = iu.spec_from_file_location("linreg_mcmc", "lin/linreg_mcmc.py"); lm = iu.module_from_spec(sp); sp.loader.exec_module(lm); sys.modules["graph_eml"] = v2; return lm
REGS, PERTS, METHODS = ("p100", "p500_n50"), ("none", "t3", "hetero", "outliers", "dense", "rho.95", "rho.99", "omit", "nonelem", "lognormal"), ("v2", "glin", "ss", "susie", "lasso")

def make(pert, reg, seed):
    pos = pert.endswith("+pos"); pert = pert.removesuffix("+pos")  # +pos: shift y and yt by the same constant so that y > 0 (Normal truth unchanged; the domain rule then runs)
    X, y, Xt, yt, beta, _ = BL.sim(seed=seed, **BL.REGIMES[reg]); N, p = X.shape; rng = np.random.default_rng(1000 + seed); b = beta.copy(); X, Xt = X.copy(), Xt.copy()
    if pert.startswith("rho"):  # block AR(1), blocks of 10 columns
        rho = float(pert[3:])
        for M in (X, Xt):
            for j in range(p):
                if j % 10: M[:, j] = rho * M[:, j - 1] + np.sqrt(1 - rho ** 2) * M[:, j]
    if pert == "dense": b = b + rng.normal(0, .05, p)
    f = lambda X: 1 + X @ b
    j1, j2 = np.flatnonzero(beta == 0)[:2]
    if pert == "nonelem": f = lambda X: 1 + X @ b + 2 * np.tanh(X[:, j1]) + np.abs(X[:, j2])
    ft, fx = f(Xt), f(X); sd = fx.std() / BL.SNR
    z = lambda n, fv: {"t3": lambda: rng.standard_t(3, n) / np.sqrt(3), "hetero": lambda: rng.standard_normal(n) * np.abs(fv) / np.sqrt(np.mean(fv ** 2))}.get(pert, lambda: rng.standard_normal(n))()
    y, yt = fx + sd * z(N, fx), ft + sd * z(len(ft), ft)
    if pert == "outliers": o = rng.random(N) < .05; y = y + o * rng.choice([-1, 1], N) * 5 * fx.std()
    if pert == "lognormal": g = lambda fv: (fv - fx.mean()) / fx.std(); y, yt = np.exp(g(fx) + .1 * rng.standard_normal(N)), np.exp(g(ft) + .1 * rng.standard_normal(len(ft)))
    if pert == "omit": k = np.flatnonzero(beta)[0]; X, Xt, b, beta = np.delete(X, k, 1), np.delete(Xt, k, 1), np.delete(b, k), np.delete(beta, k)
    if pos: c = 1 - y.min(); y, yt = y + c, yt + c; assert y.min() > 0
    return X, y, Xt, yt, beta, (None if pert == "lognormal" else b)

def run(m, X, y, Xt, yt, seed):  # -> bh (p,), n_other roots, interval half-widths (p,) or None, test prediction
    N, p = X.shape; se = None; other = 0
    if m in ("v2", "v2rule"):  # v2rule: standing domain rule (y > 0: also fit LogNormal, keep the higher logZ); y <= 0 -> Normal only
        r = BU.fit1(X, y, "normal", chains=2, seed=seed) if m == "v2" else BU.fit(X, y, "normal", chains=2, seed=seed)[1]; st, mm = r["st"], r["m"]
        fam = [f"family={r['noise']}", f"ymin={y.min():.3g}"] if m == "v2rule" else []; K = len(st.trees); _, _, J = mm.fit(st.top, st.trees, st.v[1 + K:]); rr = mm.res(st.top, mm.design(st.trees, st.v[1 + K:]) @ st.v[:1 + K])
        s = np.sqrt(np.diag(np.linalg.pinv(J.T @ J)) * (rr @ rr) / max(mm.N - len(st.v), 1)); bh, se = np.zeros(p), np.zeros(p)
        for k, e in enumerate(st.trees):
            if e[0] == "x": bh[e[1]], se[e[1]] = st.v[1 + k], s[1 + k]
            else: other += 1
        return bh, other, None if r["noise"] != "normal" else 1.645 * se, BU.pred(st, Xt), r["secs"], fam + [G.show(e) for e in st.trees if e[0] != "x"]
    if m == "glin":
        LM = load_lin(); T = 200 if reg_of(p, N) == "p100" else 8000; lm = LM.Lin(X, y, seed=seed); Ss, lps = lm.run(T); h = T // 2; S = Ss[h + int(np.argmax(lps[h:]))]; yc = y - y.mean()
        post, _, sd = LM.ols_sd(lm.design(S, X), yc, N); leaf = S < p; bh, se = np.zeros(p), np.zeros(p); bh[S[leaf]], se[S[leaf]] = post[leaf], sd[leaf]; other = int((~leaf).sum())
        return bh, other, 1.645 * se, y.mean() + lm.design(S, Xt) @ post, None, []
    if m == "ss": bh, _ = FM.spike_slab(X, y, seed)
    if m == "susie": bh, pip = FM.susie(X, y, L=max(10, p // 10)); bh = np.where(pip > .5, bh, 0.)
    if m == "lasso":
        from sklearn.linear_model import LassoCV; bh = LassoCV(cv=5, n_jobs=1, random_state=seed).fit(X, y).coef_
    return bh, 0, None, Xt @ bh + np.mean(y - X @ bh), None, []

reg_of = lambda p, N: "p100" if N > 50 else "p500_n50"

def job(a):
    pert, reg, seed, m = a; X, y, Xt, yt, beta, b = make(pert, reg, seed); t = time.time(); bh, other, hw, pr, _, oth = run(m, X, y, Xt, yt, seed); secs = time.time() - t
    sc = BL.score(beta, bh); cov = None if hw is None or b is None else [bool(abs(bh[j] - b[j]) <= hw[j]) for j in np.flatnonzero(beta) if bh[j] != 0]
    return json.dumps(dict(pert=pert, regime=reg, seed=seed, method=m, exact=bool(sc["tp"] == sc["k"] and sc["fp"] == 0 and other == 0), tp=sc["tp"], k=sc["k"], fp=sc["fp"], other_roots=other, other=oth, family=next((o[7:] for o in oth if o.startswith("family=")), None),
                           r2=float(1 - np.mean((yt - pr) ** 2) / np.var(yt)), cov=cov, secs=secs), default=lambda o: o.item())

if __name__ == "__main__":
    jobs = list(itertools.product(sys.argv[2].split(",") if len(sys.argv) > 2 else PERTS, REGS, range(5), sys.argv[1].split(",") if len(sys.argv) > 1 else METHODS))  # e.g. python stress.py v2rule lognormal,none,outliers
    with get_context("spawn").Pool(4) as pool:
        for line in pool.imap_unordered(job, jobs): print(line, flush=True)
