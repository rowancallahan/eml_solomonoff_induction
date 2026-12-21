"""Score the TRUE structure under v2's posterior and compare with the MAP. usage: python diagnose.py nguyen|susie >> results/diag_*.jsonl   (SHARD=k/n)
truth_lp = Model.state(top, true trees): Laplace-marginalised constants, the same target as the MAP's lp; MAP = bench_unified.fit (G.fast, fbadc8b), same data as run_paper.
class: search miss (truth lp > MAP lp) | prior miss (truth lp < MAP lp, truth lev > MAP lev) | likelihood miss (both lower)."""
import os, sys, itertools, numpy as np
import bench_unified as U, graph_eml as G, data_papers as D, run_paper as R
x0, x1 = ("x", 0), ("x", 1); sq, cu, ln, sn, cs = (lambda a: ("sq", a)), (lambda a: ("cube", a)), (lambda a: ("ln", a)), (lambda a: ("sin", a)), (lambda a: ("cos", a))
sh1 = lambda a: ("sh", a, 1); mul = lambda a, b: ("mul", a, b); x2, x3 = sq(x0), cu(x0); x4a, x4b = sq(x2), mul(x0, x3)
ALT = {  # target k: [(top, roots)] alternative encodings of the truth (the cheapest one under the prior is reported)
    1: [(0, [x0, x2, x3])], 2: [(0, [x0, x2, x3, x4a])], 3: [(0, [x0, x2, x3, x4a, mul(x0, x4a)]), (0, [x0, x2, x3, x4a, mul(x2, x3)])],
    4: [(0, [x0, x2, x3, x4a, mul(x0, x4a), cu(x2)]), (0, [x0, x2, x3, x4a, mul(x2, x3), sq(x3)])], 5: [(0, [mul(sn(x2), cs(x0))])], 6: [(0, [sn(x0), sn(("add", x0, x2))])],
    7: [(0, [ln(sh1(x0)), ln(sh1(x2))])], 8: [(0, [("sqrt", x0)])], 9: [(0, [sn(x0), sn(sq(x1))])], 10: [(0, [mul(sn(x0), cs(x1))])], 11: [(1, [mul(x1, ln(x0))])],
    12: [(0, [x4a, x3, sq(x1), x1])]}
def score(m, top, roots): return m.state(top, [(G.canon(e), None) for e in roots])
def info(st, p): return dict(key=U.key(st), lp=round(st.lp, 2), lev=round(st.lev, 2), lpr=round(st.lpr, 2), bits=round(float(G.bits(st.trees, p)), 1), K=len(st.trees))
def cls(t, m): return "search" if t.lp > m.lp else "prior" if t.lev > m.lev else "likelihood"
def nguyen():
    for k, seed in U.shard(itertools.product(range(1, 13), (0, 1, 2))):
        X, y0, t = D.gen(f"nguyen{k}"); y = y0 + .01 * np.sqrt(np.mean(y0 ** 2)) * np.random.default_rng(seed).standard_normal(len(y0)); Xg = R.grid(X); fg = R.truth_fn(t, X.shape[1])(*Xg.T)
        g, _ = U.fit(X, y, "normal", seed=seed); mp = g["st"]; m = G.Model(X, y, "normal"); T = [m.polish(score(m, *a)) for a in ALT[k]]; tr = max(T, key=lambda s: s.lp)
        U.emit(dict(target=f"nguyen{k}", seed=seed, numeric_ok=R.num(fg, U.pred(mp, Xg)), map=info(mp, X.shape[1]), truth=info(tr, X.shape[1]), d_lp=round(tr.lp - mp.lp, 2), d_lev=round(tr.lev - mp.lev, 2), d_lpr=round(tr.lpr - mp.lpr, 2), cls=cls(tr, mp)))
def susie():
    for k in U.shard([0, 1]):
        X, y, b, meta = D.load(f"susie_trait{k}"); g, _ = U.fit(X, y, "normal"); mp = g["st"]; m = G.Model(X, y, "normal"); S = meta["causal"]
        tr = score(m, 0, [("x", j) for j in S]); fnd = [e[1] for e in mp.trees if e[0] == "x"]; sub = score(m, 0, [("x", j) for j in [652, 772] if j in S] ) if k == 0 else None
        U.emit(dict(trait=k, truth_support=S, map=info(mp, X.shape[1]), truth=info(tr, X.shape[1]), d_lp=round(tr.lp - mp.lp, 2), d_lev=round(tr.lev - mp.lev, 2), d_lpr=round(tr.lpr - mp.lpr, 2), cls=cls(tr, mp), susier_support=info(sub, X.shape[1]) if sub else None))
if __name__ == "__main__": globals()[sys.argv[1]]()
