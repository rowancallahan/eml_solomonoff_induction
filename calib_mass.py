"""Structure-mass calibration on the classic suite (notes/structure_mass.md).
usage: SHARD=k/n python calib_mass.py run EV [SWEEPS CHAINS TARGET...] > results/mass_EV.jsonl   (EV: gN = Zellner g = N as in graph_eml.py, zs = Zellner-Siow mixture over g)
       python calib_mass.py plot gN zs   (figures/structure_mass.png, tables);  python calib_mass.py laplace
Per run: mass of the MAP state (as bench_unified), of its structure family (snapped and free forms merged), the same renormalised over visited states only,
lp of the hand-written true structure (failing targets), 90% coverage of constants (vs the noiseless refit) and of new y (MAP structure, delta method)."""
import sys, json, numpy as np
from math import lgamma
from scipy.special import logsumexp
import graph_eml as G, bench_unified as U, bench_classic as BC
x1, x2, x3 = ("x", 0), ("x", 1), ("x", 2); LNX = ("ln", x1)
TRUE = {"Bateman 5(exp(-0.2 t) - exp(-1.5 t))": (0, [("exp", ("sc", x1)), ("exp", ("sc", x1))]),
        "relativistic m0/sqrt(1-v^2/c^2)": (1, [LNX, ("ln", ("sh", ("neg", ("sq", ("div", x2, x3)))))]),
        "Planck nu^3/(exp(nu/T) - 1)": (1, [LNX, ("ln", ("sh", ("exp", ("div", x1, x2))))]),
        "Haldane 2 S/(0.5 + S + S^2/3)": (1, [LNX, ("ln", ("sh", ("add", x1, ("sc", ("sq", x1)))))]),
        "competitive inhib. 2 S/(0.5(1 + I/0.3) + S)": (1, [LNX, ("ln", ("sh", ("add", x1, ("sc", x2))))])}
LEV0, LG, RUN0 = G.Model.lev, np.linspace(-10, 40, 2001), G.run
def keep(*a, **k): m, tr = RUN0(*a, **k); m.trace = tr; return m, tr  # fit1 drops the traces; keep them for the visited-only mass
G.run = keep

START = {"competitive inhib. 2 S/(0.5(1 + I/0.3) + S)": [(), (.5, 5 / 3)], "Bateman 5(exp(-0.2 t) - exp(-1.5 t))": [(-.2,), (-1.5,)]}  # constants to start the true structure from (the default grid start fails there on some seeds)

def lev_zs(s, rss, d):  # Zellner-Siow: g ~ InvGamma(1/2, N/2); log of the g-prior Bayes factor averaged over g (quadrature in log g)
    if s.noise == "poisson": return LEV0(s, rss, d)
    N, g = s.N, np.exp(LG); lw = .5 * np.log(N / 2) - lgamma(.5) - .5 * LG - N / (2 * g)  # IG(1/2, N/2) density times dg / dlog g
    return s.c0 + logsumexp((N - 1 - d) / 2 * np.log1p(g) - (N - 1) / 2 * np.log1p(g * rss / s.zz) + lw) + np.log(LG[1] - LG[0])

def pcover(st, m, sd, Xg, fg, seed):  # 90% predictive interval for new y at Xg: sigma^2 + J cov J', cov = s^2 (J'J)^-1 on the data
    K = len(st.trees); _, _, J = m.fit(st.top, st.trees, st.v[1 + K:]); rr = m.res(st.top, m.design(st.trees, st.v[1 + K:]) @ st.v[:1 + K]); s2 = rr @ rr / (m.N - len(st.v))
    C = np.linalg.pinv(J.T @ J) * s2; mu = U.pred(st, Xg); h = 1e-6 * (1 + np.abs(st.v)); Jg = np.array([(U.pred(st, Xg, st.v + h * (np.arange(len(st.v)) == i)) - mu) / h[i] for i in range(len(st.v))]).T
    sdv = np.sqrt(np.einsum("ij,jk,ik->i", Jg, C, Jg) + s2); yg = fg + sd * np.random.default_rng(seed + 2000).standard_normal(len(fg))
    return float(np.mean(np.abs(yg - mu) <= 1.645 * sdv))

def run(ev, sweeps=40, chains=4, *names):  # names: only these targets (prefixes)
    if ev == "zs": G.Model.lev = lev_zs
    for name, lvl, seed in U.shard([(n, l, s) for n in BC.T if not names or n.startswith(names) for l in (.01, .05) for s in (0, 1, 2)]):
        X, y, Xg, fg = BC.data(name, lvl, seed); r = U.fit1(X, y, "normal", seed=seed, sweeps=int(sweeps), chains=int(chains)); m, st = r["m"], r["st"]; ok, info = U.check(r, Xg, fg, 1e-6)
        fam = lambda s: (s.top, tuple(sorted(map(repr, map(G.skel, s.trees))))); S = [s for s in m.cache.values() if np.isfinite(s.lp)]; lz = logsumexp([s.lp for s in S])
        vis = {id(s): s for t in m.trace for s in t}.values(); lzv = logsumexp([s.lp for s in vis])
        row = dict(target=name, lvl=lvl, seed=seed, ev=ev, sweeps=int(sweeps), chains=int(chains), recovered=ok, key=U.key(st), lp=st.lp, mass=r["mass"], visit=r["visit"], chains_agree=r["chains_agree"],
                   mass_fam=float(np.exp(logsumexp([s.lp for s in S if fam(s) == fam(st)]) - lz)), mass_visited=float(np.exp(logsumexp([s.lp for s in vis if fam(s) == fam(st)]) - lzv)),
                   maxerr=info and info["maxerr"], cov90=info and info["covered90"], nfree=len(st.v) - 1 - len(st.trees), pcov90=pcover(st, m, lvl * np.sqrt(np.mean(BC.f_of(name, X) ** 2)), Xg, fg, seed), secs=r["secs"])
        if name in TRUE:
            t, tr = TRUE[name]; a = m.state(t, list(zip(tr, START.get(name, [None] * len(tr))))); assert U.check(dict(st=a, m=m), Xg, fg, 1e-6)[0], name; row["truth_lp"] = a.lp
        U.emit(row)

def laplace():  # Laplace error on the true states (free constants): grid integral of exp(evidence profile over theta) vs the Gaussian approximation
    for name in ("Bateman 5(exp(-0.2 t) - exp(-1.5 t))", "Haldane 2 S/(0.5 + S + S^2/3)"):
        X, y, _, _ = BC.data(name, .01, 0); m = G.Model(X, y); t, tr = TRUE[name]; a = m.state(t, [(e, None) for e in tr]); K = len(a.trees); th = a.v[1 + K:]; n = len(th)
        f = lambda q: m.lev((r := m.res(t, m.design(a.trees, q) @ G.least_squares(lambda c: m.res(t, m.design(a.trees, q) @ c), a.v[:1 + K], method="lm").x)) @ r, K + n)
        E, h, f0 = np.eye(n), 1e-4 * (1 + np.abs(th)), f(th); H = np.array([[(f(th + h[i] * E[i] + h[j] * E[j]) - f(th + h[i] * E[i] - h[j] * E[j]) - f(th - h[i] * E[i] + h[j] * E[j]) + f(th - h[i] * E[i] - h[j] * E[j])) / (4 * h[i] * h[j]) for j in range(n)] for i in range(n)])
        S = np.linalg.inv(-H); g = [np.linspace(-6, 6, 61) * s for s in np.sqrt(np.diag(S))]; P = np.array(np.meshgrid(*g, indexing="ij")).reshape(n, -1).T
        grid = logsumexp([f(th + q) - f0 for q in P]) + sum(np.log(gi[1] - gi[0]) for gi in g); print(name, "log grid - log Laplace = %.3f nats" % (grid - .5 * np.log(np.linalg.det(2 * np.pi * S))))

def plot(evs):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    E = [0, .2, .4, .6, .8, .95, 1.0001]
    for ev in evs:
        R = [json.loads(l) for l in open(f"results/mass_{ev}.jsonl")]; rc = np.array([r["recovered"] for r in R])
        cv = np.concatenate([r["cov90"] for r in R if r["cov90"]]); print(f"\n{ev}: n={len(R)} recovered {rc.mean():.3f}, const cov90 {cv.mean():.3f} ({len(cv)}), pred cov90 {np.mean([r['pcov90'] for r in R]):.3f}")
        for col in ("mass", "mass_fam", "mass_visited"):
            m = np.array([r[col] for r in R]); b = np.digitize(m, E) - 1; rows = [(m[b == i].mean(), rc[b == i].mean(), (b == i).sum()) for i in range(len(E) - 1) if (b == i).any()]
            print(col, f"mean {m.mean():.3f}", " | ".join(f"{a:.2f}->{c:.2f} ({n})" for a, c, n in rows))
            if col == "mass_fam": plt.plot(*np.array(rows)[:, :2].T, "o-", label=ev)
        for r in R:
            if "truth_lp" in r and not r["recovered"]: print(f"  {r['target'][:28]} {r['lvl']} {r['seed']} truth-MAP lp {r['truth_lp'] - r['lp']:+.1f}  mass_fam {r['mass_fam']:.2f}  {r['key'][:50]}")
    plt.plot([0, 1], [0, 1], "k:"); plt.xlabel("reported structure mass (bin mean)"); plt.ylabel("recovered"); plt.legend(); plt.savefig("figures/structure_mass.png")

if __name__ == "__main__": run(*sys.argv[2:]) if sys.argv[1] == "run" else laplace() if sys.argv[1] == "laplace" else plot(sys.argv[2:])
