"""Measurement for notes/theory.md: every fit once, search and prior as in final-v3-fix; the scored equations are kept, so that each rule can be changed afterwards on the same set.
python rules_run.py OPEN OUT k/n     OPEN: folder of the open sets; OUT: one pickle per set.  Settings of the family test: 120 s, .92 of it for the fit, half per noise model if y > 0."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, pickle, types, numpy as np, model, bench_unified as U; from scipy.special import logsumexp
OPENSETS = {*range(820000, 820360), *range(830000, 830100), *range(845000, 845100)}; SRC, OUT = sys.argv[1:3]; k, n = map(int, sys.argv[3].split("/")); os.makedirs(OUT, exist_ok=True)
src = open(model.__file__).read(); assert src.count("< 1e12") == 2; free = types.ModuleType("free"); exec(src.replace("< 1e12", "< np.inf"), free.__dict__)  # the model without the start limit
Z = {int(q[:-2]): f for f in sorted(glob.glob(SRC + "/*.npz")) for q in np.load(f).files if q.endswith("_X")}; L = set(json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/laws_targeted.json"))) if "new_laws" in SRC else OPENSETS; assert L <= set(Z) and L <= OPENSETS | {*range(850000, 850360)}; Z = {s: f for s, f in Z.items() if s in L}
def big(m, x):  # does a start of this graph (or its constant-free column) exceed the limit?
    f = free.Model(m.X, m.y, m.noise, m.w); T = [f.init(e, d) for e in x.trees for d in range(model.NST)] if x.trees else []; T = [(x.trees[i // model.NST], th) for i, th in enumerate(T)]; return any(th is not None and np.isfinite(v := model.ev(e, m.X, iter(th))).all() and np.abs(v).max() >= 1e12 for e, th in T)
for s in sorted(Z)[k::n]:
    if os.path.exists(f"{OUT}/{s}.pkl"): continue
    z = np.load(Z[s]); X, y = z[f"{s}_X"], z[f"{s}_y"]; two = bool(y.min() > 0); B = .92 * 120; R = {}
    for noise in ["normal"] + ["lognormal"] * two:
        r = U.fit1(X, y, noise, budget=(B / 2 if noise == "normal" else B - R["normal"]["secs"]) if two else B, seed=0, max_gb=3); m = r["m"]; ok = {id(q) for q in m.finite()}; C = list(m.cache.values()); top = max(q.lp for q in C)
        keep = sorted((q for q in C if q.lp > top - 40), key=lambda q: -q.lp)[:400]; F = free.Model(X, y, noise, m.w); dead = [q for q in C if q.lev == -np.inf and q.trees and big(m, q)]; new = [F.score(q.top, q.trees) for q in dead[:40]]
        t = lambda q: (q.top, q.trees, q.lev, q.lpr, q.v); R[noise] = dict(secs=r["secs"], logZ=r["logZ"], n=len(C), kept=[(*t(q), id(q) in ok) for q in keep], st=t(r["st"]), st0=t(r["st0"]), dead=len(dead), nolimit=[t(q) for q in new])
    pickle.dump(R, open(f"{OUT}/{s}.tmp", "wb")); os.rename(f"{OUT}/{s}.tmp", f"{OUT}/{s}.pkl"); print(s, X.shape, {a: (round(q["secs"]), q["n"], q["dead"]) for a, q in R.items()}, flush=True)
