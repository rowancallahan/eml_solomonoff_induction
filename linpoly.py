"""Linear and polynomial regression as a width layer over EML terms.
  linear term:   eml(1, eml(x, 1)) = e - ln(exp x) = e - x            (depth 2, real for every real x)
  monomial unit: exp(sum_j c_j Log x_j) = prod x_j^c_j, Log = principal complex log; integer c -> real
  y = a + sum_k z_k b_k T_k(x) + N(0, s^2);  b | z ~ Zellner g-prior (g = N);  |z| ~ beta-binomial(1, 1)
p(z | y) is closed form, so subsets are enumerated exactly when there are few, else beam + swap moves.
Usage: python linpoly.py lin | poly | growth | mixed | plot"""
import itertools, json, sys, time, numpy as np
from math import comb, lgamma, log
from sklearn.linear_model import LassoCV, LinearRegression
from pysindy.optimizers import STLSQ
import wide_eml as W

C4 = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
lbeta = lambda K, k: lgamma(K + 1) - lgamma(k + 1) - lgamma(K - k + 1)

def lin_term(x):  # eml(1, eml(x, 1)) in complex arithmetic
    assert np.abs(x).max() < 300
    t = W.ceml(np.ones_like(x) + 0j, W.ceml(x + 0j, np.ones_like(x) + 0j))
    assert np.abs(t.imag).max() == 0 and np.abs(t.real - (np.e - x)).max() < 1e-12 * (1 + np.abs(x).max()); return t.real

def mono_term(X, c):  # exp(sum_j c_j Log x_j); x < 0 contributes i*pi*c_j, so integer c is real
    nz = c != 0; t = np.exp(np.log(X[:, nz] + 0j) @ c[nz])
    assert np.abs(t.imag).max() <= 1e-12 * (1 + np.abs(t.real).max()), np.abs(t.imag).max()
    assert np.allclose(t.real, np.prod(X ** c, 1), rtol=1e-10, atol=1e-12); return t.real

def monomials(p, d):  # integer exponent vectors of total degree 1..d (graded), C(p+d, d) - 1 of them
    return [np.array(c) for k in range(1, d + 1) for c in sorted({tuple(s.count(j) for j in range(p))
            for s in itertools.combinations_with_replacement(range(p), k)}, reverse=True)]

def prep(F, y):
    m, s = F.mean(0), F.std(0); assert (s > 0).all(); Z = (F - m) / s; yc = y - y.mean()
    return dict(G=Z.T @ Z, c=Z.T @ yc, yy=yc @ yc, N=len(y), K=F.shape[1], m=m, s=s, ym=y.mean())

def score(S, st, coef=False):  # log p(y | S) + log p(S) for every row of S (M, k); g-prior with g = N
    N, K, k = st["N"], st["K"], S.shape[1]; g = N
    b = np.linalg.solve(st["G"][S[:, :, None], S[:, None]], st["c"][S][..., None])[..., 0] if k else np.zeros((len(S), 0))
    R2 = np.einsum("mi,mi->m", st["c"][S], b) / st["yy"]; assert (R2 < 1).all()
    lp = (N - 1 - k) / 2 * log(1 + g) - (N - 1) / 2 * np.log1p(g * (1 - R2)) - log(K + 1) - lbeta(K, k)
    return (lp, b * g / (1 + g) / st["s"][S]) if coef else lp  # posterior-mean coefficients on raw columns

def subsets(K, kmax, chunk=200_000):
    for k in range(min(kmax, K) + 1):
        it = itertools.combinations(range(K), k)
        while (b := list(itertools.islice(it, chunk))): yield np.array(b, np.int32).reshape(len(b), k)

def beam(st, kmax, B=100, rounds=3):
    """Forward beam (keep the B best sets of each size), then swap one member for any column around the 20 best."""
    K = st["K"]; lv = np.zeros((1, 0), np.int32); out = [lv]
    for k in range(1, min(kmax, K) + 1):
        C = np.c_[np.repeat(lv, K, 0), np.tile(np.arange(K, dtype=np.int32), len(lv))]
        C = np.unique(np.sort(C, 1), axis=0); C = C[(np.diff(C, axis=1) != 0).all(1)]
        out.append(C); lv = C[np.argsort(-score(C, st))[:B]]
    for _ in range(rounds):
        sc = [score(S, st) for S in out]; top = sorted((v, i, j) for i, s in enumerate(sc) for j, v in enumerate(s))[-20:]
        for _, i, j in top:
            S = out[i][j]; k = len(S)
            if not k: continue
            R = np.repeat(S[None], k * K, 0); R[np.arange(k * K), np.repeat(np.arange(k), K)] = np.tile(np.arange(K), k)
            R = np.sort(R, 1); R = R[(np.diff(R, axis=1) != 0).all(1)]; out[k] = np.unique(np.r_[out[k], R], axis=0)
    return out

def bms(F, y, kmax, max_exh=3e6, B=100):
    """Exact Bayesian model selection over subsets of the columns of F: PIPs, MAP set, BMA coefficients."""
    st = prep(F, y); K = F.shape[1]; n = sum(comb(K, k) for k in range(min(kmax, K) + 1)); t0 = time.time()
    groups = list(subsets(K, kmax)) if n <= max_exh else beam(st, kmax, B)
    res = [score(S, st, coef=True) for S in groups]; lp = np.concatenate([r[0] for r in res])
    w = np.exp(lp - lp.max()); w /= w.sum(); pip, beta, i = np.zeros(K), np.zeros(K), 0
    for S, (l, b) in zip(groups, res):
        wi = w[i:i + len(l)]; np.add.at(pip, S.ravel(), np.repeat(wi, S.shape[1])); np.add.at(beta, S.ravel(), (wi[:, None] * b).ravel()); i += len(l)
    best = np.argmax(lp); flat = [tuple(r) for S in groups for r in S]
    return dict(pip=pip, beta=beta, map=flat[best], lp_map=lp[best], exhaustive=bool(n <= max_exh), n_sub=n,
                n_scored=len(lp), secs=time.time() - t0, st=st)

def lasso(F, y):
    m, s = F.mean(0), F.std(0); return LassoCV(cv=5, random_state=0, max_iter=50000).fit((F - m) / s, y).coef_ / s

def stlsq(F, y, grid=(.005, .01, .02, .05, .1, .2)):  # SINDy STLSQ on standardized columns, threshold by 5-fold CV
    Z = (F - F.mean(0)) / F.std(0); yc = (y - y.mean()) / y.std(); fold = np.arange(len(y)) % 5
    cv = [np.mean([np.mean((yc[fold == f] - Z[fold == f] @ STLSQ(threshold=t).fit(Z[fold != f], yc[fold != f]).coef_.ravel()) ** 2)
                   for f in range(5)]) for t in grid]
    return STLSQ(threshold=grid[int(np.argmin(cv))]).fit(Z, yc).coef_.ravel() * y.std() / F.std(0)

def metrics(bhat, beta, sel):
    T, Sel = set(np.flatnonzero(beta)), set(sel)
    return dict(exact=T == Sel, fp=len(Sel - T), fn=len(T - Sel), rmse=float(np.sqrt(np.mean((bhat - beta) ** 2))))

def dump(name, rows):
    with open(f"results/linpoly_{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")

def run_lin(seeds=20, N=100):
    rows = []
    for p, dense, corr, seed in itertools.product((5, 10), (0, 1), (0, 1), range(seeds)):
        r = np.random.default_rng(seed); Sig = (.8 if corr else 0.) ** np.abs(np.subtract.outer(range(p), range(p)))
        X = r.multivariate_normal(np.zeros(p), Sig, N); beta = np.zeros(p)
        idx = np.arange(p) if dense else r.choice(p, 3, replace=False); beta[idx] = r.choice([-1, 1], len(idx)) * r.uniform(.5, 2, len(idx))
        y = 1 + X @ beta + r.normal(0, 1, N)
        e = bms(lin_term(X), y, kmax=p); beta_eml = -e["beta"]  # coefficient on (e - x_j) is -beta_j
        ols = LinearRegression().fit(X, y); res = y - ols.predict(X); M = np.c_[np.ones(N), X]
        se = np.sqrt(np.diag(np.linalg.inv(M.T @ M))[1:] * (res @ res) / (N - p - 1))
        bl = lasso(X, y); row = dict(p=p, dense=dense, corr=corr, seed=seed, beta=beta, pip=e["pip"], b_eml=beta_eml,
                                     b_ols=ols.coef_, b_lasso=bl, map=e["map"], n_sub=e["n_sub"], secs=e["secs"])
        for k, (b, sel) in dict(eml=(beta_eml, np.flatnonzero(e["pip"] > .5)), ols=(ols.coef_, np.flatnonzero(np.abs(ols.coef_ / se) > 1.96)),
                                lasso=(bl, np.flatnonzero(bl))).items(): row[k] = metrics(b, beta, sel)
        if not dense:  # the full wide_eml pipeline: depth-2 pure-EML library, no monomial units
            t0 = time.time(); lib = W.library(X, D=2, mono=0); top = W.posterior(X, y, lib, links=("id",))[0][0]
            cols = [int(np.argmax([abs(np.corrcoef(lib["Phi"][:, k], X[:, j])[0, 1]) for j in range(p)])) for k in top["S"]]
            lin = all(max(abs(np.corrcoef(lib["Phi"][:, k], X[:, j])[0, 1]) for j in range(p)) > 1 - 1e-9 for k in top["S"])
            row["wide"] = dict(K=lib["Phi"].shape[1], exact=lin and set(cols) == set(idx), secs=time.time() - t0, mass=top["mass"])
        rows.append(row); print(p, dense, corr, seed, {k: row[k]["exact"] for k in ("eml", "ols", "lasso")}, row.get("wide", ""), flush=True)
    dump("linear", rows)

def sim_poly(p, d, seed, N=300, nterms=None, noise=.2):
    r = np.random.default_rng(seed); mons = monomials(p, d); top = [i for i, c in enumerate(mons) if c.sum() == d]
    nt = nterms or r.integers(4, 7); first = r.choice(top); rest = r.choice([i for i in range(len(mons)) if i != first], nt - 1, replace=False)
    beta = np.zeros(len(mons)); idx = np.r_[first, rest]; beta[idx] = r.choice([-1, 1], nt) * r.uniform(.5, 2, nt)
    X = r.uniform(-2, 2, (N, p)); F = np.stack([mono_term(X, c) for c in mons], 1); f = F @ beta
    return X, F, beta, f + r.normal(0, noise * f.std(), N)

def fit_poly(F, y, beta, kmax=8, lassos=True):
    e = bms(F, y, kmax); sel = list(e["map"]); b = np.zeros(F.shape[1])
    b[sel] = np.linalg.lstsq(np.c_[np.ones(len(y)), F[:, sel]], y, rcond=None)[0][1:]
    truth = np.flatnonzero(beta)[None].astype(np.int32)
    row = dict(K=F.shape[1], exhaustive=e["exhaustive"], n_sub=e["n_sub"], n_scored=e["n_scored"], secs=e["secs"],
               search_fail=bool(score(truth, e["st"])[0] > e["lp_map"] + 1e-9), eml=metrics(b, beta, sel), pip=e["pip"])
    if lassos:
        bl, bs = lasso(F, y), stlsq(F, y)
        row |= dict(lasso=metrics(bl, beta, np.flatnonzero(bl)), stlsq=metrics(bs, beta, np.flatnonzero(bs)))
    return row

def run_poly(seeds=20, p=5):
    rows = []
    for (reg, N, noise), d, seed in itertools.product((("easy", 300, .2), ("hard", 100, .5)), range(2, 7), range(seeds)):
        X, F, beta, y = sim_poly(p, d, seed, N, noise=noise); row = dict(case=f"deg{d}", reg=reg, d=d, seed=seed, beta=beta) | fit_poly(F, y, beta)
        rows.append(row); print(reg, row["case"], seed, {k: row[k]["exact"] for k in ("eml", "lasso", "stlsq")}, row["search_fail"], f"{row['secs']:.1f}s", flush=True)
    mons = monomials(5, 2); names = ["x%d" % (j + 1) for j in range(5)]
    for seed in range(seeds):  # named example: y = linear(x1..x5) + 0.5 x1 x2 + 0.3 x3^2
        r = np.random.default_rng(100 + seed); X = r.normal(0, 1, (300, 5)); F = np.stack([mono_term(X, c) for c in mons], 1)
        beta = np.zeros(len(mons)); key = [tuple(c) for c in mons]; beta[:5] = [1, -.8, .6, 1.2, -.5]  # graded: first 5 are x_j
        beta[key.index((1, 1, 0, 0, 0))], beta[key.index((0, 0, 2, 0, 0))] = .5, .3
        y = 1 + F @ beta + r.normal(0, .5, 300); row = dict(case="lin+2", reg="easy", d=2, seed=seed, beta=beta) | fit_poly(F, y, beta)
        row["names"] = ["*".join(f"{n}^{k}" if k > 1 else n for n, k in zip(names, c) if k) for c in mons]
        rows.append(row); print("lin+2", seed, {k: row[k]["exact"] for k in ("eml", "lasso", "stlsq")}, flush=True)
    dump("poly", rows)

def run_growth(kmax=6):
    rows = []; st = prep(np.random.default_rng(0).normal(size=(300, 40)), np.random.default_rng(1).normal(size=300))
    S = np.sort(np.random.default_rng(2).random((200_000, 40)).argsort(1)[:, :kmax], 1).astype(np.int32)
    t0 = time.time(); score(S, st); rate = len(S) / (time.time() - t0)  # exhaustive cost: subsets of size kmax per second
    for p, d in itertools.product((2, 5, 10), range(1, 6)):
        K = comb(p + d, d) - 1; n = sum(comb(K, k) for k in range(min(kmax, K) + 1))
        X, F, beta, y = sim_poly(p, d, 0, nterms=min(4, K)); r = fit_poly(F, y, beta, kmax=kmax, lassos=False)
        rows.append(dict(p=p, d=d, K=K, n_sub=n, exh_secs_est=n / rate, rate=rate, secs=r and r["secs"], exhaustive=r and r["exhaustive"],
                         exact=r and r["eml"]["exact"])); print(rows[-1], flush=True)
    dump("growth", rows)

def mixed_lib(X):  # depth-2 pure EML + monomial units (<= 2 vars) + exp(T) = eml(T, 1) for every depth-2 tree T
    lib = W.library(X, D=2, mono=2); lb = 1 + np.log2(X.shape[1] + 1)
    new = [(t, 0) for t in lib["trees"] if isinstance(t, tuple) and t[0] != 'm']
    T = lib["trees"] + new; V = np.array([W.ev(t, X) for t in T]); B = np.r_[lib["bits"], [lib["bits"][lib["trees"].index(t)] + 1 + lb for t, _ in new]]
    real = np.abs(V.imag).max(1) <= 1e-9 * (1 + np.abs(V.real).max(1)); T, V, B = W.dedupe([T[i] for i in np.flatnonzero(real)], V[real], B[real], W.affine_key)
    return dict(trees=T, bits=B, Phi=V.real.T)

def run_mixed(seeds=5, N=300):
    f = lambda X: 2 * X[:, 0] * X[:, 1] + 3 * np.exp(-X[:, 2]) + np.log(X[:, 3]); rows = []
    for sd, seed in itertools.product((.02, .1), range(seeds)):
        r = np.random.default_rng(seed); X = r.uniform(.5, 3, (N, 5)); y = f(X) + r.normal(0, sd, N); Xt = r.uniform(.5, 3, (2000, 5))
        t0 = time.time(); lib = mixed_lib(X); top = W.posterior(X, y, lib, links=("id",))[0][0]
        want = [W.affine_key(v + 0j) for v in (X[:, 0] * X[:, 1], np.exp(-X[:, 2]), np.log(X[:, 3]))]
        S0 = tuple(k for k in range(lib["Phi"].shape[1]) if W.affine_key(lib["Phi"][:, k] + 0j) in want); assert len(S0) == 3
        gap = top["score"] - max(e[0] for e in W.exact(S0, "id", lib["Phi"], y, W.log_prior(lib["bits"])))  # > 0: truth loses
        mu, small = W.refit(top, lib, Xt, f(Xt)); ok = np.abs(mu - f(Xt)).max() / np.abs(f(Xt)).max() < 1e-8 and small > 1e-3
        s = np.linspace(.1, 6, 200); Xs = np.tile(1.5, (200, 5)); Xs[:, 2] = Xs[:, 3] = s  # slice: x3 = x4 = s (train box .5..3)
        F = lambda X: np.stack([np.ones(len(X)), *[W.ev(lib["trees"][k], X).real for k in top["S"]]], 1)
        th = np.linalg.lstsq(F(X), y, rcond=None)[0]; row = dict(sd=sd, seed=seed, gap=gap, K=lib["Phi"].shape[1], formula=str(W.to_sympy(top, lib, 5)),
                 mass=top["mass"], recovered=bool(ok), secs=time.time() - t0, slice=s, f_slice=f(Xs), eml_slice=F(Xs) @ th,
                 r2_eml=1 - np.mean((F(Xt) @ th - f(Xt)) ** 2) / np.var(f(Xt)))
        for d in (3, 4):
            mons = monomials(5, d); P = lambda X: np.stack([np.prod(X ** c, 1) for c in mons], 1); m, s = P(X).mean(0), P(X).std(0)
            las = LassoCV(cv=5, random_state=0, max_iter=50000).fit((P(X) - m) / s, y); pr = lambda X: las.predict((P(X) - m) / s)
            row |= {f"r2_lasso{d}": 1 - np.mean((pr(Xt) - f(Xt)) ** 2) / np.var(f(Xt)), f"lasso{d}_slice": pr(Xs), f"lasso{d}_nnz": int((las.coef_ != 0).sum())}
        rows.append(row); print(sd, seed, f"gap {gap:.2f}", row["formula"], row["recovered"], f"R2 eml {row['r2_eml']:.6f} lasso3 {row['r2_lasso3']:.4f} lasso4 {row['r2_lasso4']:.4f}", f"{row['secs']:.1f}s", flush=True)
    dump("mixed", rows)

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    L = lambda n: [json.loads(l) for l in open(f"results/linpoly_{n}.jsonl")]; lin, poly, gro, mix = L("linear"), L("poly"), L("growth"), L("mixed")
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5)); ax = ax.ravel()
    sel = [r for r in lin if r["p"] == 10 and r["corr"] and not r["dense"]]; bt = np.concatenate([r["beta"] for r in sel])
    for (k, n), c, mk in zip([("b_ols", "OLS"), ("b_lasso", "LassoCV"), ("b_eml", "EML lin + exact BMS")], C4[1:3] + C4[:1], "s^o"):
        ax[0].scatter(bt, np.concatenate([r[k] for r in sel]), s=14, c=c, marker=mk, alpha=.55, label=n)
    ax[0].plot([-2, 2], [-2, 2], c="gray", lw=.8); ax[0].set(xlabel="true β", ylabel="estimated β",
              title="(a) p=10, 3 nonzero, ρ=0.8, N=100 (20 seeds)"); ax[0].legend(frameon=False)
    ds = range(2, 7); Kd = [next(r["K"] for r in poly if r["d"] == d and r["case"] != "lin+2") for d in ds]
    for (m, n), c in zip([("eml", "EML exact BMS"), ("lasso", "poly LassoCV"), ("stlsq", "STLSQ (CV thr.)")], [C4[0], C4[2], C4[3]]):
        for reg, ls in (("easy", "-"), ("hard", "--")):
            ax[1].plot(ds, [np.mean([r[m]["exact"] for r in poly if r["case"] == f"deg{d}" and r["reg"] == reg]) for d in ds], "o" + ls, c=c,
                       label=f"{n}, {'N=300, σ=.2sd(f)' if reg == 'easy' else 'N=100, σ=.5sd(f)'}")
    ax[1].set_xticks(ds, [f"d={d}\nK={k}" for d, k in zip(ds, Kd)]); ax[1].set(ylabel="exact support recovery", ylim=(-.03, 1.03),
              title="(b) p=5 random sparse polynomials (4-6 terms), 20 seeds"); ax[1].legend(frameon=False, fontsize=7, handlelength=3.5)
    for j, p in enumerate((2, 5, 10)):
        g = [r for r in gro if r["p"] == p]; d = [r["d"] for r in g]
        ax[2].semilogy(d, [r["K"] for r in g], "o-", c=C4[j], label=f"p={p}: K = C(p+d,d)-1"); ax[2].semilogy(d, [r["n_sub"] for r in g], "o--", c=C4[j], alpha=.6)
        ax[3].semilogy(d, [r["exh_secs_est"] for r in g], "o--", c=C4[j], label=f"p={p} exhaustive (est.)")
        ax[3].semilogy([r["d"] for r in g if r["secs"]], [r["secs"] for r in g if r["secs"]], "o-", c=C4[j], label=f"p={p} measured (beam if >3e6)")
    ax[2].set(xlabel="polynomial degree d", ylabel="count", title="(c) library size K (solid), subsets of size ≤ 6 (dashed)"); ax[2].legend(frameon=False)
    ax[3].axhline(3600, c="gray", lw=.8, ls=":"); ax[3].text(1, 4500, "1 hour", color="gray")
    ax[3].set(xlabel="polynomial degree d", ylabel="seconds (1 core)", title="(c') run time"); ax[3].legend(frameon=False, fontsize=8, handlelength=3.5); [a.set_xticks(range(1, 6)) for a in ax[2:4]]
    m = mix[0]; ax[4].axvspan(.5, 3, color="gray", alpha=.12, label="training box")
    ax[4].plot(m["slice"], m["f_slice"], c="k", lw=2.5, label="truth"); ax[4].plot(m["slice"], m["eml_slice"], c=C4[0], ls="--", lw=2, label="EML posterior top")
    for d, c in ((3, C4[1]), (4, C4[2])): ax[4].plot(m["slice"], m[f"lasso{d}_slice"], c=c, label=f"poly-{d} LassoCV (R²={m[f'r2_lasso{d}']:.4f})")
    ax[4].set(ylim=(np.min(m["f_slice"]) - 3, np.max(m["f_slice"]) + 3), xlabel="x3 = x4 = s  (x1 = x2 = x5 = 1.5)", ylabel="y",
              title="(d) y = 2x1x2 + 3exp(-x3) + ln x4"); ax[4].legend(frameon=False, fontsize=8)
    ex = [r for r in poly if r["case"] == "lin+2"]; pip = np.mean([r["pip"] for r in ex], 0); nz = np.array(ex[0]["beta"]) != 0
    ax[5].bar(range(len(pip)), pip, color=[C4[0] if t else C4[1] for t in nz]); ax[5].set_xticks(range(len(pip)), ex[0]["names"], rotation=70, fontsize=8)
    ax[5].set(ylabel="posterior inclusion prob. (mean of 20 seeds)", title="(e) linear(x1..x5) + 0.5x1x2 + 0.3x3²: blue = true term")
    fig.tight_layout(); fig.savefig("figures/linpoly.png", dpi=130)

if __name__ == "__main__":
    {"lin": run_lin, "poly": run_poly, "growth": run_growth, "mixed": run_mixed, "plot": plot}[sys.argv[1]]()
