"""Total of the program's prior (page e5cda9e: .677, .712, .727 with 1, 5, 100 inputs), my own estimator: draw ordered lists of K terms from the code itself; weight = 2^(length as drawn - length of the sorted order) * orders of equal terms; what is no valid spelling weighs 0.
python check/total.py DRAWS.  Seeds 7440100 + ..; also the claim that written parts and pointers do not depend on the order."""
import os, sys, math, itertools, numpy as np
from multiprocessing import Pool
from fractions import Fraction
from collections import Counter
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]; sys.setrecursionlimit(5000)
import model as M
P = {o: 2. ** -b for o, b in M.PRIOR["bits"].items()}; assert abs(sum(P.values()) - 1) < 1e-12; NAMES, CUM = list(P), np.cumsum(list(P.values())); W0 = P["x"]
A = 1. / np.arange(2, 200001) ** 2.; A = np.cumsum(A / A.sum()); D = 1. / np.arange(1, 200001) ** 2.; D = np.cumsum(D / D.sum())
class Bad(Exception): pass
def term(r, p, seen, size, root):
    size[0] += 1
    if size[0] > 300: raise Bad
    if root and r.random() < .5: return ("x", int(r.integers(p)))
    o = NAMES[int(np.searchsorted(CUM, r.random() * CUM[-1]))]
    while root and o == "x": o = NAMES[int(np.searchsorted(CUM, r.random() * CUM[-1]))]       # other terms: share / (1 - W0)
    if o == "x": return ("x", int(r.integers(p)))
    if o == "1": return ("1",)
    if o == "pointer":
        if not seen: raise Bad
        size[1] += math.log2(len(seen))                                                       # what this draw really cost
        return seen[int(r.integers(len(seen)))] or (_ for _ in ()).throw(Bad())             # a part not finished: no tree
    i = len(seen); seen.append(None)
    if o in ("sc", "sh"):
        if r.random() < .75: seen.pop(i); return (o, term(r, p, seen, size, False))
        k = (int(np.searchsorted(A, r.random())) + 1) * (1 if r.random() < .5 else -1); d = int(np.searchsorted(D, r.random())) + 1
        if math.gcd(k, d) > 1: raise Bad
        e = (o, term(r, p, seen, size, False), Fraction(k, d))
    else: e = (o, *[term(r, p, seen, size, False) for _ in range(2 if o in M.B else 1)])
    if M.nth(e): seen.pop(i)                                                                  # holds a free number: not a part that can be pointed to
    elif e in seen: raise Bad                                                                 # written again though a pointer is due
    else: seen[i] = e
    return e
def counts(T):  # sum of log2(number of parts so far) over the pointers, as model.bits prices them
    seen, t = set(), 0.
    def go(e):
        nonlocal t
        if e[0] in ("x", "1"): return
        if e in seen: t += math.log2(len(seen)); return
        if not M.nth(e): seen.add(e)
        for k in M.kids(e): go(k)
    for e in T: go(e)
    return t
def job(a):
    p, K, n, s = a; r = np.random.default_rng([7440100, p, K, s]); w = np.zeros((n, 2)); big = 0.
    for i in range(n):
        try: size = [0, 0.]; seen = []; T = [term(r, p, seen, size, True) for _ in range(K)]
        except Bad: continue
        c = Counter(T)
        if any(v > 1 and not M.nth(t) for t, v in c.items()): continue
        d = 2 ** (M.bits(T, p, .5) - counts(T) + size[1] - M.bits(sorted(T, key=repr), p, .5)) * math.prod(math.factorial(v) for v in c.values()); w[i, 0] = d; w[i, 1] = d * all(M.canon(t) == t for t in T); big = max(big, d)
    return p, K, w.sum(0), (w ** 2).sum(0), n, big
if __name__ == "__main__":
    n = int(sys.argv[1]); r = np.random.default_rng(7440199); bad = 0
    def count(T):
        seen, ptr = set(), 0
        def go(e):
            nonlocal ptr
            if e[0] in ("x", "1"): return
            if e in seen: ptr += 1; return
            if not M.nth(e): seen.add(e)
            for k in M.kids(e): go(k)
        for t in T: go(t)
        return len(seen), ptr
    for i in range(3000):
        q = [M.canon(M_) for M_ in [("ln", ("x", 0)), ("exp", ("ln", ("x", 0))), ("mul", ("ln", ("x", 0)), ("exp", ("ln", ("x", 0)))), ("sin", ("sc", ("ln", ("x", 0)))), ("sq", ("exp", ("ln", ("x", 0)))), ("add", ("ln", ("x", 0)), ("sq", ("exp", ("ln", ("x", 0)))))]]; T = [q[j] for j in r.permutation(6)[:4]]; bad += len({count(o) for o in itertools.permutations(T)}) > 1
    print("written parts and pointers depend on the order in %d of 3000 lists" % bad)
    J = [(p, K, n // 4, s) for K in range(1, 9) for p in (1, 5, 100) for s in range(4)]; R = {}
    with Pool(2) as Q:
        for p, K, a, b, m, big in Q.imap_unordered(job, J): o = R.setdefault((p, K), [0., 0., 0, 0.]); o[0] = o[0] + a; o[1] = o[1] + b; o[2] += m; o[3] = max(o[3], big)
    for p, page in ((1, .677), (5, .712), (100, .727)):
        t = np.full(2, .5); v = np.zeros(2); last = None
        for K in range(1, 9): a, b, m, big = R[p, K]; mean = a / m; t = t + mean / 2 ** (K + 1); v = v + (b / m - mean ** 2) / m / 4 ** (K + 1); last = mean / 2 ** (K + 1)
        print("%d inputs: page %.3f | all argument orders %.4f (error %.4f), only sorted arguments %.4f; K = 8 adds %.4f; largest single weight %.1f" % (p, page, t[0], v[0] ** .5, t[1], last[0], max(R[p, K][3] for K in range(1, 9))))
