"""Truths drawn from the prior, on the enumerated spaces of reference.py, at least one term.   python calibration.py a|b OUT k/n | report OUT*.jsonl
a: 300 data sets, space of case 1 (2 inputs, 30 rows; seeds 7_000_000 + i); b: 100, space of case 6 without its three-term sums (1 input, 40 rows; seeds 7_100_000 + i).
sigma = 1, intercept (exp output: exp(a)) uniform on 0 to 200, coefficients from the g-prior, free constants from the Cauchy density of the reference; not finite on the box: equation and constant drawn again.  X fixed by the case.
Exact: linear output in full, exp output only for equations within 10 nats of the best by today's score (coarse grid); the left-out ones get today's score.
Reported: rank of the truth (uniform if the posterior is right) and stated share of the best equation against how often it is the truth, for the exact posterior and for the fast answer (its equations inside the space, at least one term)."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, time, numpy as np, model as M, infer, reference as R; from scipy.special import logsumexp; from math import pi
if sys.argv[1] in "ab":
    mode = sys.argv[1]; k_, n_ = map(int, sys.argv[3].split("/")); case, base, count = dict(a=(1, 7_000_000, 300), b=(6, 7_100_000, 100))[mode]; X, y0 = R.data(case); N = len(X); G, T, P = R.space(X, 1 + 0 * y0, R.CASES[case][4], 2); G = [q for q in G if 1 <= len(q[1]) <= 2]; m0 = M.Model(X, y0); lpr = np.array([m0.lprior(*q) for q in G]); pr = np.exp(lpr - logsumexp(lpr)); K = {(t, tuple(sorted(map(str, (R.key(e, P) for e in S))))): i for i, (t, S) in enumerate(G)}
    lo, hi = X.min(0), X.max(0); C = {}; o = open(f"{sys.argv[2]}_{mode}_{k_}.jsonl", "w")
    for s in range(count)[k_::n_]:
        rng = np.random.default_rng(base + s)
        while True:
            i0 = int(rng.choice(len(G), p=pr)); top, S = G[i0]; th = []
            for e in S:
                if M.nth(e): v = M.ev(e[1][1], X, None); t = R.SCALE * np.tan(pi * (rng.random() - .5)); th.append(t / np.ptp(v) if e[1][0] == "sc" else t * np.abs(v).mean())
            it = iter(th); F = np.array([M.ev(e, X, it) for e in S]).T; it = iter(th)
            if all(M.finite(e, lo, hi, it) for e in S) and np.isfinite(F).all() and np.linalg.svd((q := F - F.mean(0)) / np.linalg.norm(q, axis=0), compute_uv=False)[-1] > 1e-5: break
        Z = F - F.mean(0); a = rng.uniform(0, 200); b = np.sqrt(N) * np.linalg.inv(np.linalg.cholesky(Z.T @ Z)).T @ rng.standard_normal(len(S)); y = (a * np.exp(Z @ b / a) if top else a + Z @ b) + rng.standard_normal(N); t0 = time.time()
        m = M.Model(X, y); s0 = m.score(0, []).lev; own = np.array([m.score(*q).lev for q in G]) - s0; E = own.copy(); near = lpr + own > (lpr + own).max() - 10
        for i, (tp, Q) in enumerate(G):
            if any(map(M.nth, Q)) or tp and near[i]: E[i] = R.exact(tp, Q, X, y, 0, C)
        lp = lpr + E; lp[~np.isfinite(lp)] = -np.inf; p = np.exp(lp - logsumexp(lp)); u = float(p[lp > lp[i0]].sum() + rng.random() * p[lp == lp[i0]].sum()); b_ = int(np.argmax(p)); te = time.time() - t0
        f, _ = infer.fast(X, y, seed=0); got = {}
        for q in f.finite():
            i = K.get((q.top, tuple(sorted(map(str, (R.key(R.same(e), P) for e in q.trees)))))) if q.trees else None
            if i is not None: got[i] = max(got.get(i, -np.inf), q.lp)
        I = np.array(sorted(got)); h = np.array([got[i] for i in I]); w = np.exp(h - logsumexp(h)); bf = int(I[np.argmax(w)]); uf = float(w[h > got[i0]].sum() + rng.random() * w[h == got[i0]].sum()) if i0 in got else None
        print(json.dumps(dict(seed=base + s, top=top, terms=len(S), const=len(th), u=u, best=float(p[b_]), hit=b_ == i0, near=int(near.sum()), fast_u=uf, fast_best=float(w.max()), fast_hit=bf == i0, same=bf == b_, missing=float(1 - p[I].sum()), true_share_fast=float(p[bf]), secs=[round(te, 1), round(time.time() - t0 - te, 1)])), file=o, flush=True)
else:
    from scipy.stats import kstest
    for mode in "ab":
        Q = [json.loads(l) for f in sys.argv[2:] if f"_{mode}_" in f for l in open(f)]
        if not Q: continue
        n = len(Q); g = lambda k: np.array([q[k] for q in Q], float); print(f"## {mode}: {n} data sets")
        for name, u, b, h in (("exact", g("u"), g("best"), g("hit")), ("fast", None, g("fast_best"), g("fast_hit"))):
            e = np.sqrt((b * (1 - b)).sum()) / n; print(f"  {name}: best equation, mean stated {b.mean():.3f}, is the truth {h.mean():.3f}, difference {b.mean() - h.mean():+.3f} (error {e:.3f}): {'MET' if abs(b.mean() - h.mean()) <= max(.05, 2.6 * e) else 'FAILED'}" + (f"; rank uniform: KS p {kstest(u, 'uniform').pvalue:.3f} {'MET' if kstest(u, 'uniform').pvalue > .01 else 'FAILED'}" if u is not None else ""))
        U = [q["fast_u"] if q["fast_u"] is not None else 1. for q in Q]; print(f"  fast: truth never scored {np.mean([q['fast_u'] is None for q in Q]):.3f}, exact missing mass {g('missing').mean():.3f}; same best equation as exact {g('same').mean():.3f}; mean stated {g('fast_best').mean():.3f}, mean true share of that equation {g('true_share_fast').mean():.3f}")
        for lo_, hi_ in ((0, .3), (.3, .6), (.6, .9), (.9, 1.01)):
            J = [q for q in Q if lo_ <= q["fast_best"] < hi_]
            if J: print(f"    fast, stated {lo_} to {min(hi_, 1)}: {len(J)} sets, mean stated {np.mean([q['fast_best'] for q in J]):.3f}, right {np.mean([q['fast_hit'] for q in J]):.3f}")
