"""Score the truth under the v2 model for gap runs without a stored diagnostic (nguyen, wide, odd)."""
import sys, pickle; sys.path.insert(0, ".")
import numpy as np, graph_eml as G, grid_mae as GM, rand_diag as RD, bench_unified as U
from rand_diag import *
T = {"nguyen2": [(0, [sq(sq(a)), cu(a), sq(a), a])], "nguyen3": [(0, [mul(sq(a), cu(a)), sq(sq(a)), cu(a), sq(a), a])], "nguyen4": [(0, [sq(cu(a)), mul(sq(a), cu(a)), sq(sq(a)), cu(a), sq(a), a])],
     "nguyen6": [(0, [sn(a), sn(add(a, sq(a)))])], "nguyen7": [(0, [ln(sh(a, F(1))), ln(sh(sq(a), F(1)))]), (0, [ln(sh(a)), ln(sh(sq(a)))])], "nguyen10": [(0, [mul(sn(a), cs(b))])],
     "exp(.5x1)+x2x3": [(0, [ex(sc(a)), mul(b, c)])], "I.12.2": RD.LAW["Coulomb"], "I.6.2": RD.LAW["I.6.2"], "Gaussian": RD.LAW["Gaussian"], "I.10.7": RD.LAW["relativistic"]}
out = pickle.load(open("mae_gap/gap3.pkl", "rb"))
for d in out:
    if d["diag"] or d["exact"] or d["k"][0] == "random": continue
    s, c, k = d["k"]; X, y, _ = GM.data(s, c, k); m = G.Model(X, y, d["noise"]); m.Pf = X[:48]; top, R = RD.parse(d["v2"]); mp = m.state(top, [(t, None) for t in R]); assert U.key(mp) == d["v2"]
    enc = next(v for n, v in T.items() if c.startswith(n)); best = None
    for t, R2 in enc:
        R2 = tuple(sorted(map(G.canon, R2), key=repr)); st = m.polish(m.state(t, [(e, None) for e in R2]))
        if np.isfinite(st.lp) and (best is None or st.lp > best[0]): best = (st.lp, RD.parts(m, t, st.trees, st.lev), U.key(st))
    if best is None: d["diag"] = dict(cls="unscored"); print(s, c, k, "truth not finite under", d["noise"]); continue
    mq = RD.parts(m, top, mp.trees, mp.lev); D = {q: round(best[1][q] - mq[q], 2) for q in mq}; cls = "search" if best[0] > mp.lp + .01 else "prior" if D["lev"] > 0 else "likelihood"
    d["diag"] = dict(cls=cls, d_lp=round(best[0] - mp.lp, 2), D=D, tk=best[2]); print(s, c, k, d["noise"], cls, d["diag"]["d_lp"], D, "|", d["v2"][:50], "| T", best[2][:60])
pickle.dump(out, open("mae_gap/gap4.pkl", "wb"))
