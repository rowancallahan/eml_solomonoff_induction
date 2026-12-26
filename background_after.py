"""Exploratory, after the marks were read: today's stored equation kept as it is, the background added to it afterwards (t = its best value given this equation, prior on g; numbers of the equation refitted with it).  Rows for step2_grade.py.   python background_after.py OPEN RULES ROWS.jsonl [rest]     rest: the 448 sets that were not in the run
Third arm: today's line of many small effects INSTEAD of the equation where its evidence is larger."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, pickle, numpy as np, model as M, infer, background as B, bench_unified as U; from certificate_gain import _text; from scipy.special import logsumexp
SEEDS = [*range(820000, 820360, 5), *range(830000, 830100, 5), *range(845000, 845100, 5)]; SEEDS = SEEDS if len(sys.argv) < 5 else [s for s in [*range(820000, 820360), *range(830000, 830100), *range(845000, 845100)] if s not in SEEDS]; OPEN, RULES = sys.argv[1:3]; Z = {int(q[:-2]): f for f in glob.glob(OPEN + "/*.npz") for q in np.load(f).files if q.endswith("_X")}; text = _text(); o = open(sys.argv[3], "w")
for s in SEEDS:
    z = np.load(Z[s]); X, y = z[f"{s}_X"], z[f"{s}_y"]; R = pickle.load(open(f"{RULES}/{s}.pkl", "rb")); w = max(R, key=lambda n: R[n]["logZ"]); top, T, _, _, v = R[w]["st"]; e = text(top, T, v); t, kept = 0., e
    if w == "normal" and not top:
        b = B.Background(X, .5); L = []
        for a in (0., *M.BGRID): m = infer.Model(X, y, prior=dict(g="hyper")); b.whiten(m, a, y); l, v2, _ = m.fit(0, T, v[1 + len(T):]) if T else (m.score(0, []).lev, m.score(0, []).v, 0); L.append((l, a, v2))
        l, t, v2 = max(L, key=lambda q: q[0])
        if t: u = b.effects(t, y - U.pred(M.State(0, T, 0, 0, v2), X)) * b.ok / b.sd / np.sqrt(b.ok.sum()); kept = text(0, T, v2) + " + " + " + ".join([repr(float(-b.mu @ u))] + [f"({float(q)!r})*x{j + 1}" for j, q in enumerate(u) if q])
    D = {n: infer.dense(M.Model(X, y, n)) for n in R}; n = max(D, key=lambda n: D[n].lev); d = D[n]; inst = text(d.top, d.trees, d.v) if d.lev > R[w]["logZ"] else e
    for a, x in (("today", e), ("today + background", kept), ("small effects instead", inst)): print(json.dumps(dict(seed=s, arm=a, secs=1., status="ok", expr=x, t=t, terms=len(T))), file=o)
