"""Checks of graph_eml.py v2, outside the headline path. usage: python check_v2.py check13 | mixcheck | kernelcheck | gap_pn | kraft | pathcheck > results/v2_NAME.jsonl"""
import sys, numpy as np
from scipy.special import logsumexp
import graph_eml as G
from bench_unified import emit, key
x = ("x", 0); LNC = ("ln", ("sh", x))

def check13():
    """allometric, Michaelis-Menten, Arrhenius (bench_classic truths, 1% noise, seed 0): truth = pipeline's form; old = the old graph MCMC's MAP
    (notes/single_graph_posterior.md). The old Michaelis-Menten MAP has two copies of ln(x + c): best over all pairs of grid starts."""
    import bench_classic as BC
    C = {"allometric 3.4 M^0.75": ((1, [("ln", x)]), (0, [("sqrt", x), x])), "Michaelis-Menten 2 S/(0.5 + S)": ((1, [("ln", ("sh", ("inv", x)))]), (0, [LNC, LNC])),
         "Arrhenius 5 exp(-4/T)": ((1, [("inv", x)]), (0, [("ln", ("sh", ("cube", x)))]))}
    for name, (tr, old) in C.items():
        X, y, _, _ = BC.data(name, .01, 0); m = G.Model(X, y); a = m.state(tr[0], [(e, None) for e in tr[1]]); V = [th for _, th in G.variants(LNC, X)]
        lo = max(m.fit(0, (LNC, LNC), np.r_[t1, t2])[0] for t1 in V for t2 in V if t1 < t2) + m.lprior(0, (LNC, LNC)) if old[1][0] == LNC else m.state(old[0], [(e, None) for e in old[1]]).lp
        emit(dict(suite="check13", target=name, truth_lp=round(a.lp, 2), old_map_lp=round(lo, 2), truth_minus_old=round(a.lp - lo, 2), truth_fit=a.v.tolist()))
        assert a.lp > lo, name

def mixcheck(sweeps=1500, chains=8):
    """MH exactness: 8 cold chains (4 from the screen's best state, 4 from the empty graph), pooled visits after burn-in vs the posterior mass among all scored structures."""
    import bench_classic as BC
    rng = np.random.default_rng(0); Xl = rng.standard_normal((60, 3)); P = {"linear p=3, weak signal": (Xl, 1 + .35 * Xl[:, 0] + .25 * Xl[:, 1] + rng.standard_normal(60))}
    X, y, _, _ = BC.data("Michaelis-Menten 2 S/(0.5 + S)", .05, 0, n=40); P["Michaelis-Menten, N=40, 5% noise"] = (X, y)
    for name, (X, y) in P.items():
        m = G.Model(X, y); tr = G.run(m, chains, (1.,), sweeps, 5); h = [s for t in tr for s in t[sweeps // 5:]]; lp = np.array([s.lp for s in m.cache.values()]); Z = logsumexp(lp[np.isfinite(lp)])
        top = sorted(m.cache.values(), key=lambda s: -s.lp)[:6]; fr = [h.count(s) / len(h) for s in top]; ms = [float(np.exp(s.lp - Z)) for s in top]; per = [[t[sweeps // 5:].count(s) / (sweeps - sweeps // 5) for s in top[:2]] for t in tr]
        sh = float(np.max(np.abs(np.array(fr) / sum(fr) - np.array(ms) / sum(ms))))  # shares among the 6: mass is normalised over scored structures only, visits also go to others
        emit(dict(suite="mixcheck", problem=name, states=[key(s) for s in top], visit=np.round(fr, 3).tolist(), mass=np.round(ms, 3).tolist(), max_abs_diff=round(max(abs(a - b) for a, b in zip(fr, ms)), 3),
                  max_share_diff=round(sh, 3), per_chain_top2=np.round(per, 2).tolist(), n_scored=len(m.cache), acc=m.acc))
        assert sh < .05, (name, fr, ms)

def kernelcheck(n=20000):
    """Proposal ratios: from a state x propose n times with each move (nothing accepted); for the most proposed x' propose n times back.
    The log ratio the move reports must equal log(freq(x' -> x) / freq(x -> x')). (block reaches a state by several paths, each with its own ratio: range shown.)"""
    import bench_classic as BC, collections
    X, y, _, _ = BC.data("Michaelis-Menten 2 S/(0.5 + S)", .05, 0, n=40); m = G.Model(X, y); m.build(); ln = ("ln", x)
    class Rec(G.Chain):
        def mh(s, st2, lq): s.log.append((st2, lq))
    def props(st, mv, seed):
        ch = Rec(st, 1., seed); ch.log = []; [getattr(m, mv)(ch) for _ in range(n)]; c = collections.Counter(s for s, _ in ch.log); return {s: (c[s] / n, [l for s2, l in ch.log if s2 is s]) for s in c}
    for mv in G.MOVES:
        x0 = m.state(0, [(ln, None)] + [(x, None)] * (mv == "block")); P = props(x0, mv, 1)
        for x2 in sorted([s for s in P if s is not x0 and np.isfinite(s.lev)], key=lambda s: -P[s][0])[:4]:
            Q = props(x2, mv, 2); emp = float(np.log(Q[x0][0] / P[x2][0])); used = (min(P[x2][1]), max(P[x2][1])); se = float(np.sqrt(1 / (n * Q[x0][0]) + 1 / (n * P[x2][0])))
            emit(dict(suite="kernelcheck", move=mv, x=key(x0), x2=key(x2), q_fwd=round(P[x2][0], 4), q_rev=round(Q[x0][0], 4), log_ratio_empirical=round(emp, 3), log_ratio_used=np.round(used, 3).tolist(), se=round(se, 3)))
            assert used[0] - 4 * se - 1e-9 <= emp <= used[1] + 4 * se + 1e-9, (mv, key(x2), emp, used, se)

def gap_pn():
    """p > n with one interaction (bench_linreg, N = 50): exact log posterior of the true graph (5 inputs + the product) vs the reported MAP, the empty graph and the main effects alone."""
    import json, bench_linreg as BL
    rows = {(r["regime"], r["seed"]): r for r in map(json.loads, open("results/v2_linreg.jsonl"))}
    for name, seed in [(n, s) for n in ("p500_n50_int", "p1000_n50_int") for s in range(5)]:
        X, y, _, _, beta, g = BL.sim(seed=seed, **BL.REGIMES[name]); m = G.Model(X, y); T = [(("x", int(j)), None) for j in np.flatnonzero(beta)]
        e, a, b = m.state(0, []), m.state(0, T), m.state(0, T + [(G.canon(("mul", ("x", g[0]), ("x", g[1]))), None)]); r = rows[name, seed]
        emit(dict(suite="gap_pn", regime=name, seed=seed, map_lp=r["lp"], map_K=r["K"], empty_lp=round(e.lp, 1), main_effects_lp=round(a.lp, 1), truth_lp=round(b.lp, 1), truth_minus_map=round(b.lp - r["lp"], 1)))

def deepcheck(steps=40000):
    """graph_eml.deep on a tiny space (p = 1, N = 40, unaries exp / ln, <= 3 nodes per root, <= 2 roots), closed under the move by enumeration: (1) qto() (summed label
    weights) equals the proposal's actual distribution over states; (2) the exact transition matrix of the deep kernel is in detailed balance with the posterior."""
    G.UN, G.NMAX, G.KMAX = ["exp", "ln"], 3, 2; rng = np.random.default_rng(0); X = rng.uniform(.5, 3, (40, 1))
    m = G.Model(X, np.exp(.3 * X[:, 0]) + .8 * np.exp(-X[:, 0]) + .35 * rng.standard_normal(40)); m.build(level=0); S, Q, todo = {}, {}, [m.state(0, [])]
    while todo:
        x = todo.pop()
        if x in S: continue
        S[x] = len(S); T = G.table(m, x); w = G.lw(T, 1.); w = np.exp(w - logsumexp(w)); Q[x] = {}
        for i in np.flatnonzero(w > 0): z = m.state(x.top, G.build(T, i)); Q[x][z] = Q[x].get(z, 0) + w[i]
        todo += [z for z in Q[x] if z.lev > -G.INF]
    pi = np.array([x.lp for x in S]); pi = np.exp(pi - logsumexp(pi)); P = np.zeros((len(S), len(S))); nq = 0
    for x, i in S.items():
        for z, q in Q[x].items():
            if z in S and z is not x: nq += 1; assert abs(np.exp(G.qto(x, G.table(m, x), z, 1.)) - q) < 1e-9 * q; P[i, S[z]] = q * min(1, pi[S[z]] * Q[z].get(x, 0) / (pi[i] * q))
    P[np.diag_indices(len(S))] = 1 - P.sum(1); fl = pi[:, None] * P; db = np.abs(fl - fl.T).max()
    ch = G.Chain(m.state(0, []), 1., 0); ch.mv = "deep"; cnt = np.zeros(len(S))  # the real kernel (two-stage accept included): visit frequencies vs pi
    for _ in range(steps): m.deep(ch); cnt[S[ch.st]] += 1
    emit(dict(suite="deepcheck", states=len(S), state_pairs=nq, max_db_violation=db, max_stationarity_violation=np.abs(pi @ P - pi).max(), steps=steps, max_visit_minus_pi=np.abs(cnt / steps - pi).max()))
    assert db < 1e-12 and P.min() >= -1e-12 and np.abs(cnt / steps - pi).max() < .02

def kraft():
    """(B) The code is a prefix code: per-node symbol sum <= 1 (rationals summed to 3000), top sum = 1, K sum = 1. (A) lp is a function of the structure: two fresh models, different visit orders."""
    import bench_classic as BC, math
    R = sum(2. ** -G.rat_bits(G.Fraction(sg * n, d)) for n in range(1, 3000) for d in range(1, 3000 // n + 1) if math.gcd(n, d) == 1 for sg in (1, -1)); assert R <= 1.061, R
    const = 2. ** -G.CF + 2. ** -G.CR * R; node = (.75 + .5 + G.ZOP - (1 - const) * (2. ** -G.BITS["sc"] + 2. ** -G.BITS["sh"])) / 2 ** G.LZ; top = (1 + .25) / 1.25
    assert const <= 1 and node <= 1 and abs(top - 1) < 1e-12, (const, node, top)
    X, y, _, _ = BC.data("damped exp(-0.3 t) cos(2 t)", .05, 0); S = [(0, [(("sin", ("sc", x)), None)]), (0, [(("exp", ("sc", x)), None), (x, None)]), (1, [(LNC, None)]), (0, [(("exp", ("sc", x)), None)] * 2)]
    a, b = G.Model(X, y), G.Model(X, y); b.build(); la = [a.state(*t).lp for t in S]; lb = [b.state(t, [(e, (9.9,) * G.nth(e)) for e, _ in it]).lp for t, it in S[::-1]][::-1]
    emit(dict(suite="kraft", rational_sum=R, constant_sum=const, node_sum=node, top_sum=top, lp_first=la, lp_other_order_and_starts=lb)); assert la == lb, (la, lb)

def pathcheck():
    """p > 12 with an empty greedy path: same MAP as with the path."""
    rng = np.random.default_rng(0); X = rng.standard_normal((60, 13)); y = 1 + 2 * X[:, 0] - X[:, 3] + .3 * rng.standard_normal(60); g0 = G.Model.greedy; R = []
    for g in (g0, lambda s, k: []): G.Model.greedy = g; m = G.Model(X, y); G.run(m, 2, sweeps=10, mv=dict(informed=1.), level=-1, vs=()); R.append(key(max(m.cache.values(), key=lambda s: s.lp)))
    G.Model.greedy = g0; emit(dict(suite="pathcheck", keys=R)); assert R == ["x1 + x4"] * 2, R

def peelcheck():
    """Every state the posterior takes over from peel (adopt) has model.py's prior, and an evidence confirmed by a refit from its own constants or by model.score alone (.5 nat), on 6 development draws."""
    import bench_synth as S; up = n = creep = 0
    for s in (750000, 751000, 752001, 752005, 752006, 753008):
        D = S.data(s); m = G.Model(D["X"], D["y"], D["noise"]); m.build(vs=(), level=-1); st, tab = G.peel(m, m.state(0, [])); T = [x for z in sorted(tab.values(), key=lambda x: -x.lp)[:G.NTOP] if np.isfinite(z.lp) for x in [m.adopt(z)] if np.isfinite(x.lp)]
        for x in T:
            d = m.fit(x.top, x.trees, x.v[1 + len(x.trees):])[0] - x.lev; n += 1; up += d > 1e-2; creep += d < -1e-3  # up: stopped by the iteration limit of model.fit; creep: rank-deficient in the limit (c -> infinity), finite only because model.fit stops
            assert d > -1e-3 or x.lev - G.model.Model.score(m, x.top, x.trees).lev < .5, (s, key(x), d)
        assert all(abs(m.lprior(x.top, x.trees) - x.lpr) < 1e-9 for x in T), s
    emit(dict(suite="peelcheck", draws=6, states=n, refit_higher=int(up), creeping=int(creep)))

def densecheck():  # Model.dense: evidence = the marginal density of the centred data at every scale, coefficients = ridge averaged over the scales
    import model as M; rng = np.random.default_rng(0)
    for N, p in ((30, 5), (20, 60)):
        X = rng.standard_normal((N, p)) * rng.uniform(.5, 3, p); y = 1 + X @ rng.standard_normal(p) * .5 + rng.standard_normal(N); D = M.Model(X, y).dense(); Z = (X - X.mean(0)) / X.std(0); C = np.linalg.svd(np.ones((1, N)))[2][1:]; t = C @ y; lam = [min(1., r * (N - 1) / (Z * Z).sum()) for r in M.RHO]
        f = np.array([-.5 * np.linalg.slogdet(V)[1] - (N - 1) / 2 * np.log(t @ np.linalg.solve(V, t)) for l in lam for V in [C @ (np.eye(N) + l * Z @ Z.T) @ C.T]]); w = np.exp(f - M.logsumexp(f)); b = sum(u * np.linalg.solve(Z.T @ Z + np.eye(p) / l, Z.T @ (y - y.mean())) for u, l in zip(w, lam)) / X.std(0)
        assert abs(D.lev - (M.lgamma((N - 1) / 2) - (N - 1) / 2 * np.log(np.pi) - np.log(N) / 2 + M.logsumexp(f) - np.log(len(f)))) < 1e-8 and np.abs(b - D.v[1:]).max() < 1e-8
    print("densecheck passed")
def lincheck():
    """Prior of the linear part (Model.pk): over all subsets of the inputs it sums to v2's mass of the constant (no other root; with Model.dense), and to v2's plain-term token x at most 2 next to n roots, so the whole prior sums to <= 1.
    Equations with no or one plain term next to a non-linear root: v2's price up to one constant.  Fast scores = exact scores for adds, deletes, swaps and pairs, linear and mixed states, both tops."""
    import model as M, itertools; c = np.log1p(2 ** -(1 + M.LZ)); v2 = lambda top, T, p: M.lgamma(len(T) + 1) - sum(M.lgamma(T.count(e) + 1) for e in set(T)) - M.LN2 * (len(T) + 1 + 2 * top + np.log2(1.25) + M.bits(T, p)); X0 = np.random.default_rng(0).standard_normal((20, 9)); F = [("sin", ("x", 0)), ("exp", ("sc", ("x", 0))), ("exp", ("sc", ("x", 0)))]
    for p, top in itertools.product((1, 2, 5, 9), (0, 1)):
        m = M.Model(X0[:, :p], np.arange(20.) + 1); S = [tuple(("x", j) for j in q) for k in range(p + 1) for q in itertools.combinations(range(p), k)]; tot = lambda O: sum(np.exp(m.lprior(top, tuple(sorted(O + x, key=repr)))) for x in S)
        assert abs(tot(()) + (0 if top else np.exp(m.dense().lpr)) - (.1 if top else .4) * np.exp(-c)) < 1e-9
        for n in (1, 2, 3): O = tuple(F[:n]); a = np.exp(v2(top, O, p) - c); assert abs(tot(O) - a * (1 + (n + 1) / 2 * 2 ** -(1 + M.LZ) * 2 * p / (p + 1))) < 1e-9 * a; assert all(abs(m.lprior(top, tuple(sorted(O + x, key=repr))) + c - v2(top, O + x, p)) < 1e-9 for x in S if len(x) < 2)
    rng = np.random.default_rng(1); n = 0
    for p, top in ((14, 0), (5, 0), (5, 1)):
        X = rng.uniform(.5, 3, (60, p)); eta = X[:, :3].sum(1) + np.sin(X[:, 3]) + .3 * rng.standard_normal(60); y = np.exp(eta / 2) if top else eta; m = G.Model(X, y, "lognormal" if top else "normal"); m.extra = [((u, ("x", 3)), ()) for u in ("sin", "ln", "sq")]; m.build(level=G.LIN if p < 12 else -1, vs=() if p > 12 else None); x = lambda *J: [(("x", j), ()) for j in J]; f = [(("sin", ("x", 3)), ())]
        for it in ([], x(0), x(0, 1, 4), f, f + x(0), f + x(0, 1, 2, 4), f + [(("ln", ("x", 3)), ())] + x(0, 1)):
            st = m.state(top, it); assert np.isfinite(st.lp); nb, cur, _, kp = m.nbr(st, 1.); nT, T = len(m.pt), [(e, ()) for e in m.pt]; ok = np.array([not G.nth(e) for e in m.pt])
            for i in np.flatnonzero(nb > -1e300):
                out = None if i < nT else kp[i - nT] if i < nT + len(kp) else kp[(i - nT - len(kp)) // nT]; j = i if i < nT else None if i < nT + len(kp) else (i - nT - len(kp)) % nT; e = m.state(top, [q for k, q in enumerate(st.items()) if k != out] + ([T[j]] if j is not None else []))
                if j is None or ok[j]: assert not np.isfinite(e.lp) or abs(nb[i] - cur - e.lp + st.lp) < 1e-6, (it, i, nb[i] - cur, e.lp - st.lp); n += 1
            Tt, en, s1, s2 = m.tables(top, st, 1.); ex = lambda *a: m.state(top, st.items() + [T[Tt[b]] for b in a]).lp if ok[Tt[list(a)]].all() else np.nan; d = np.array([ex(a) - s1[a] for a in np.flatnonzero(s1 > -1e300)] + [ex(a, b) - s2[a, b] for a, b in np.argwhere(s2 > -1e300)[:400]]); d = d[np.isfinite(d)]; assert np.ptp(d) < 1e-6, (it, np.ptp(d)); n += len(d)
    print("lincheck passed", n, "fast scores")

if __name__ == "__main__": globals()[sys.argv[1]]()
