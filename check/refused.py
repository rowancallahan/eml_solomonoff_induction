"""Why model.py refuses equations with a constant that blind.py scores: at every start, which rule fires."""
import json, os, numpy as np, compare as C, model as M
from ast import literal_eval as L
from collections import Counter
R = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/compare.json")); ref = [q for q in R if np.isfinite(q[8]) and not np.isfinite(q[9]) and q[4]]
def data(i):  # as in compare.job
    p, n, noise, truth = C.CFG[i]; r = np.random.default_rng(7400100 + i); X = r.uniform(.5, 3, (n, p)); f = C.TRUTH[truth](X)
    return X, {"normal": lambda: f + .2 * r.normal(size=n), "lognormal": lambda: f * np.exp(.2 * r.normal(size=n)), "poisson": lambda: r.poisson(3 * f) * 1.}[noise]()
def exact_degenerate(t, X):  # rank lost at arbitrary constants: two ways to write one function
    n = sum(map(M.nth, t)); lo = 1
    for s in range(4):
        th = np.random.default_rng(s).uniform(.5, 2, n); b = np.arange(1, len(t) + 2) * .7; f = lambda v: M.Model.design(m, t, v) @ b
        J = np.c_[M.Model.design(m, t, th), np.array([(f(th + 1e-5 * e) - f(th - 1e-5 * e)) / 2e-5 for e in np.eye(n)]).T]
        if not np.isfinite(J).all(): continue
        J = J / np.maximum(np.linalg.norm(J, axis=0), 1e-300); sv = np.linalg.svd(J, compute_uv=False); lo = min(lo, sv[-1] / sv[0])
    return lo < 1e-6
def exact_degenerate_(t, X, y, noise): global m; m = M.Model(X, y, noise); return exact_degenerate(t, X)
K = Counter(); ex = {}
for q in ref if __name__ == "__main__" else ():
    X, y = data(q[0]); m = M.Model(X, y, C.CFG[q[0]][2]); t = tuple(sorted(map(C.tr, L(q[1])), key=repr)); why = set()
    if exact_degenerate(t, X): K["two ways to write one function (named in the text)"] += 1; continue
    for d in range(4):
        th = [m.init(e, d + 4 * t[:i].count(e)) for i, e in enumerate(t)]
        if None in th: why.add("no start"); continue
        lev, v, J = m.fit(q[2], t, np.array([c for h in th for c in h], float))
        if v is None: why.add("start above 1e12"); continue
        rr = m.res(q[2], m.design(t, v[1 + len(t):]) @ v[:1 + len(t)]); why.add("mean outside the range of the noise model" if (np.abs(rr) >= m.big).any() else "constant ran to a limit (rank lost at the fit)" if J is not None and np.isfinite(J).all() else "derivative not finite")
    k = " / ".join(sorted(why)); K[k] += 1; ex.setdefault(k, []).append((C.CFG[q[0]], q[2], q[1]))
if __name__ == "__main__": print(len(ref), "refused"); [print(v, k, *ex.get(k, [])[:2]) for k, v in K.most_common()]
