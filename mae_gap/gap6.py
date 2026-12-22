"""Recovery-neutral test: on the reported equation only, drop the intercept when BIC prefers it (linear coefficients refit, inner constants kept). All v2 runs of the six suites, normal noise, identity top."""
import sys, json, numpy as np; sys.path.insert(0, ".")
import graph_eml as G, grid_mae as GM, rand_diag as RD, bench_unified as U
SU = ("random", "fair_term", "new_forms", "wide", "nguyen", "odd"); R = [r for r in GM.rows() if r["method"] == "v2" and r["suite"] in SU and r["status"] == "ok" and r["noise"] == "normal" and not r["expr"].startswith("exp:") and r["expr"] and len(r["expr"]) < r["cap"]]
out = []
for r in R:
    X, y, pts = GM.data(r["suite"], r["case"], r["seed"]); m = G.Model(X, y, "normal"); m.Pf = X[:48]; top, T = RD.parse(r["expr"]); st = m.state(top, [(t, None) for t in T]); K = len(T); assert top == 0
    if not np.isfinite(st.lp) or K == 0: continue
    D = m.design(st.trees, st.v[1 + K:]); b = np.linalg.lstsq(D[:, 1:], y, rcond=None)[0]; rss1, rss0 = ((y - D @ st.v[:1 + K]) ** 2).sum(), ((y - D[:, 1:] @ b) ** 2).sum(); drop = len(y) * np.log(rss0 / rss1) < np.log(len(y))
    v0 = np.r_[0, b, st.v[1 + K:]]; med = np.median(y); e = [[min(1, np.abs(U.pred(st, Z, v) - f).mean() / np.abs(f - med).mean()) for Z, f in pts] for v in (st.v, v0 if drop else st.v)]
    out.append(dict(suite=r["suite"], case=r["case"], seed=r["seed"], exact=r["exact"], drop=bool(drop), a=e[0], b=e[1]))
json.dump(out, open("mae_gap/gap6.json", "w"))
for name, Q in (("all", out), ("exact", [o for o in out if o["exact"]]), ("not exact", [o for o in out if not o["exact"]])):
    d = [o for o in Q if o["drop"]]; A, B = np.array([o["a"] for o in Q]), np.array([o["b"] for o in Q])
    print(name, "n", len(Q), "dropped", len(d), "capped mean in", A[:, 0].mean().round(4), "->", B[:, 0].mean().round(4), "ex", A[:, 1].mean().round(4), "->", B[:, 1].mean().round(4), "| worse in/ex among dropped", sum(o["b"][0] > o["a"][0] * 1.1 + 1e-3 for o in d), sum(o["b"][1] > o["a"][1] * 1.1 + 1e-3 for o in d), "better", sum(o["b"][0] < o["a"][0] * .9 - 1e-3 for o in d), sum(o["b"][1] < o["a"][1] * .9 - 1e-3 for o in d))
