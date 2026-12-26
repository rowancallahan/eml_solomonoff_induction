"""Equations with a constant that Model.score refuses (rank lost at the fit) although Model.fit itself, from other starts, finds a regular optimum.  Uses compare.json."""
import json, os, itertools, numpy as np, compare as C, model as M, refused as Q
from ast import literal_eval as L
from collections import Counter
from multiprocessing import Pool
G = (-3, -1, -.3, -.1, -.03, .03, .1, .3, 1, 3)
def job(q):
    X, y = Q.data(q[0]); t = tuple(sorted(map(C.tr, L(q[1])), key=repr))
    if Q.exact_degenerate_(t, X, y, C.CFG[q[0]][2]): return None
    m = M.Model(X, y, C.CFG[q[0]][2]); n = sum(map(M.nth, t)); S = [np.array(s, float) for s in (itertools.product(G, repeat=n) if n == 1 else itertools.product(G[::3] + G[1::4], repeat=2))]
    assert not np.isfinite(m.score(q[2], t).lev); f = max((m.fit(q[2], t, s)[0] for s in S), default=-np.inf); return q, f - m.score(0, ()).lev
if __name__ == "__main__":
    with Pool(2) as P: R = [r for r in P.imap_unordered(job, Q.ref, 16) if r]
    ok = [(q, f) for q, f in R if np.isfinite(f)]; print("refused by score, not two ways to write one function: %d; regular optimum from another start: %d" % (len(R), len(ok)))
    print("by noise and output:", dict(Counter((C.CFG[q[0]][2], "exp" if q[2] else "plain") for q, _ in ok))); D = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/compare.json")); top = {}
    for d in D: top[d[0]] = max(top.get(d[0], -1e9), d[7] + d[9])
    near = sorted(((top[q[0]] - q[7] - f, q[0], q[2], q[1]) for q, f in ok)); print("behind the best of its set, nats: %d within 3, %d above the best" % (sum(a[0] < 3 for a in near), sum(a[0] < 0 for a in near))); [print("  %.2f" % a[0], C.CFG[a[1]], "exp" if a[2] else "plain", a[3]) for a in near[:6]]
