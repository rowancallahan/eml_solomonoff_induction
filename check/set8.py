"""The three misses of part 3, by the program's own score, and with other seeds of the search."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, numpy as np, full as Fu, model as M, infer as G
from multiprocessing import Pool
x = lambda j: ("x", j); BETTER = {8: (x(0), x(1), ("cos", ("exp", x(1)))), 13: (("exp", x(2)), ("eml", x(0), x(0))), 21: (("eml", x(0), x(4)),)}; keep = {}
def data(i):  # X, y exactly as in full.one: stopped at the call of the program
    class Stop(Exception): pass
    def grab(X, y, *a, **k): keep["d"] = X, y; raise Stop
    old, G.fast = G.fast, grab
    try: Fu.one(i)
    except Stop: pass
    G.fast = old; return keep["d"]
def job(a):
    i, s = a; X, y = data(i); m, _ = G.fast(X, y, "normal", seed=s); b = max(m.finite(), key=lambda q: q.lp); t = BETTER[i]; q = m.score(0, t); r = max((m.score(0, t) for _ in (0,)), key=lambda z: z.lp)
    return i, s, " + ".join(map(M.show, b.trees)), b.top, round(b.lp - m.score(0, ()).lp, 2), round(q.lp - m.score(0, ()).lp, 2), bool(m.finite([q])), (0, tuple(sorted(t, key=repr))) in m.cache, m.trace
if __name__ == "__main__":
    for l in open("full.jsonl"):
        d = json.loads(l)
        if d["i"] in BETTER: print(d["i"], "truth", d["truth"], "scored", d["scored"])
    with Pool(2) as P: [print(*r) for r in P.imap(job, [(i, s) for i in BETTER for s in (0, 1, 2)])]
