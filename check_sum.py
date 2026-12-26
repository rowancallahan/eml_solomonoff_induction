"""Total of today's prior WITH parts shared between terms (notes/theory_pure.md, step 4), about 30 s.  python check_sum.py
Total = sum over sets S of K! 2^-L(S in sorted order) = sum over ordered sequences s of 2^-L(sorted s) = mean over draws s ~ q of 2^-L(sorted s) / q(s), for any q that reaches every s. Unbiased but for trees above CAP symbols and fractions beyond 59; q = the program's shares, pointers uniform over the finished parts."""
import numpy as np; from math import log2, gcd; from multiprocessing import Pool
import model as M
B = M.PRIOR["bits"]; SY = list(B); PS = np.cumsum([2. ** -B[o] for o in SY]); CAP = 300
RAT = [(f"{a}/{b}" if b > 1 else str(a), 2. ** -(1 + 2 * log2(abs(a) + 1) + 2 * log2(b)) / M.RSUM) for a in [k * g for k in range(1, 60) for g in (1, -1)] for b in range(1, 60) if gcd(a, b) == 1]; RC = np.cumsum([v for _, v in RAT]); assert RC[-1] <= 1
class Dead(Exception): pass  # a draw outside the space: weight 0
def draw(r, p, fin, lg, left, root=False):
    """one tree; fin: finished parts without free numbers; lg[0] += log2 q"""
    left[0] -= 1
    if left[0] < 0: raise Dead
    while True:
        i = int(np.searchsorted(PS, r.random()))
        if i >= len(SY): raise Dead
        o = SY[i]
        if not (root and o == "x"): break  # a formed term: drawn from the rest, share / (1 - W0)
    lg[0] -= B[o]
    if o == "x": lg[0] -= log2(p); return ("x", int(r.integers(p))), False
    if o == "1": return ("1",), False
    if o == "pointer":
        if not fin: raise Dead
        lg[0] -= log2(len(fin)); return fin[int(r.integers(len(fin)))], False
    if o in ("sc", "sh"):
        free = r.random() < .75; a = ()
        if not free:
            k = int(np.searchsorted(RC, r.random()))
            if k >= len(RAT): raise Dead
            a = (RAT[k][0],); lg[0] += log2(RAT[k][1])
        lg[0] += log2(.75 if free else .25); c, f = draw(r, p, fin, lg, left); e = (o, c, *a); f = f or free
    else:
        k = [draw(r, p, fin, lg, left) for _ in range(2 if o in M.B else 1)]; e = (o, *[c for c, _ in k]); f = any(g for _, g in k)
        if o in M.COMM and repr(e[1]) > repr(e[2]): raise Dead  # not the canonical way of writing
    if not f:
        if e in fin: raise Dead  # the program would have used a pointer
        fin.append(e)
    return e, f
def one(r, p, K):
    fin, lg, T = [], [0.], []
    try:
        for _ in range(K):
            if r.random() < .5: lg[0] -= 1 + log2(p); T.append(("x", int(r.integers(p))))
            else: lg[0] -= 1 + log2(1 - M.W0); T.append(draw(r, p, fin, lg, [CAP], True)[0])
    except Dead: return 0., 0.
    if any(T.count(t) > 1 and not M.nth(t) for t in T): return 0., 0.
    return 2. ** (-M.bits(sorted(T, key=repr), p, .5) - lg[0]), 2. ** (-M.bits(T, p, .5) - lg[0])  # program; the order as drawn (a prefix code: at most 1)
def job(a):
    p, K, s, n = a; r = np.random.default_rng(100 * K + 10 * p + s); return a, np.array([one(r, p, K) for _ in range(n)])
if __name__ == "__main__":
    J = [(p, K, s, 30000) for p in (1, 5, 100) for K in range(1, 11) for s in range(4)]
    with Pool() as P: R = P.map(job, J, chunksize=1)
    for p in (1, 5, 100):
        tot = np.array([.5, .5]); var = 0.
        for K in range(1, 11):
            w = np.concatenate([v for a, v in R if a[:2] == (p, K)]); m, e = w.mean(0), w.std(0) / len(w) ** .5; print(f"inputs {p}, K {K:2}: program {m[0]:.4f} +- {e[0]:.4f}, true sum over orders {m[1]:.4f} +- {e[1]:.4f}, largest weight {w[:, 0].max():.1f}"); tot += m / 2 ** (K + 1); var += (e[0] / 2 ** (K + 1)) ** 2
        print(f"inputs {p}, up to 10 terms: TOTAL program {tot[0]:.4f} +- {var ** .5:.4f}, true sum over orders {tot[1]:.4f}")
