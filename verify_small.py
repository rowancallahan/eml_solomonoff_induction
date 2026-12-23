"""An independent check of the model on a case small enough to compute EVERYTHING.      python verify_small.py DIR     (DIR = the package: model.py, infer.py)
Part A computes the posterior from its definition alone and imports nothing of the package.  Part B compares the package with it.
A graph G is a set S of K expression trees t_k, and a switch top:   y = a + sum_k b_k t_k(x) + noise   (top 0)    or   y = exp(a + sum_k b_k t_k(x)) + noise   (top 1).
Posterior:  p(G | y)  is proportional to  2^-L(G) x p(y | G):  short formulas are likelier beforehand, and a formula must then pay for itself by its fit."""
import sys, itertools, collections, numpy as np
from math import log, log2, lgamma
from scipy.optimize import least_squares
from scipy.special import logsumexp
np.seterr(all="ignore")
# ================ A. from the definition
# --- length L(G) in bits.  Every symbol costs its own price + LZ; LZ makes the shares 2^-price of all possible symbols sum to 1.
U = dict(sq=2.5, inv=3, sqrt=3, cube=4, exp=2, ln=2, sin=3.5, cos=3.5, neg=4); B = dict(eml=1, add=2, mul=2, sub=2.5, div=2.5); FREE = dict(sc=2, sh=2)  # FREE: c * t and c + t with a free c, not used here
LZ = log2(1 / 2 + 1 / 4 + 1 / 2 + sum(2 ** -b for b in [*U.values(), *B.values(), *FREE.values()]))  # inputs, the constant 1, pointers, operations
F = dict(sq=lambda a: a * a, inv=lambda a: 1 / a, sqrt=np.sqrt, cube=lambda a: a ** 3, exp=np.exp, ln=np.log, sin=np.sin, cos=np.cos, neg=lambda a: -a,
         eml=lambda a, b: np.exp(a) - np.log(b), add=lambda a, b: a + b, mul=lambda a, b: a * b, sub=lambda a, b: a - b, div=lambda a, b: a / b)
def length(S, p, parent=False):  # parent: a pointer also counts the unfinished operations around it as possible targets (the package does)
    seen = []
    def L(t):
        if t[0] == "x": return LZ + 1 + log2(p)
        if t[0] == "1": return LZ + 2
        if t in seen: return LZ + 1 + log2(len(seen))  # a part that was written before: a pointer to it
        if parent: seen.append(t)
        c = LZ + (U | B)[t[0]] + sum(map(L, t[1:])); seen.extend([] if parent else [t]); return c
    return sum(map(L, S))
def log_prior(top, S, p): K = len(S); return lgamma(K + 1) - log(2) * (K + 1 + length(S, p) + 2 * top)  # K! orders of a set; K itself costs K + 1 bits
# --- evidence: a flat, sigma ~ 1 / sigma, b ~ Zellner's g-prior with g = N, all integrated out; relative to the graph without trees
def value(t, X): return X[:, t[1]] if t[0] == "x" else np.ones(len(X)) if t[0] == "1" else F[t[0]](*[value(c, X) for c in t[1:]])
def log_evidence(top, V, y):  # V: columns 1, t_1(x), ..
    N, K = len(y), V.shape[1] - 1; s = np.linalg.svd(V / np.linalg.norm(V, axis=0), compute_uv=False)
    if s[-1] < 1e-5 * s[0]: return -np.inf  # the trees say the same thing twice
    Q = np.linalg.qr(V)[0]
    if top: r = least_squares(lambda q: np.exp(Q @ q) - y, Q.T @ np.log(y), jac=lambda q: np.exp(Q @ q)[:, None] * Q, xtol=1e-15, ftol=1e-15, gtol=1e-15).fun
    else: r = y - Q @ (Q.T @ y)
    return (N - 1 - K) / 2 * log(1 + N) - (N - 1) / 2 * log(1 + N * (r @ r) / ((y - y.mean()) @ (y - y.mean())))
# --- every tree up to 3 symbols.  Not finite somewhere in the range of the data: out.  Same function up to a + b t: one tree, the shortest.
def smooth(t, Z): return t[0] in "x1" or all(smooth(c, Z) for c in t[1:]) and (t[0] not in ("inv", "div") or np.ptp(np.sign(value(t[-1], Z))) == 0) and np.isfinite(value(t, Z)).all()
def trees(X):
    p = X.shape[1]; L = {1: [("x", j) for j in range(p)] + [("1",)]}; Z = np.array(list(itertools.product(*[np.linspace(a, b, 61) for a, b in zip(X.min(0), X.max(0))]))); out = {}
    for n in (2, 3): L[n] = [(o, t) for o in U for t in L[n - 1]] + [(o, a, b) for o in B if n == 3 for a in L[1] for b in L[1] if o not in ("add", "mul") or repr(a) <= repr(b)]
    for t in sorted(L[1] + L[2] + L[3], key=lambda t: length([t], p)):
        if smooth(t, Z) and np.ptp(v := value(t, X)) > 1e-9 * (1 + np.abs(v).max()): v = v - v.mean(); out.setdefault(tuple(np.round(v / v[np.argmax(np.abs(v))], 7) + 0.), t)
    return list(out.values())
rng = np.random.default_rng(1); X = rng.uniform([.5, .6], [2., 3.], (30, 2)); y = 3 + .6 * X[:, 0] * X[:, 1] + .6 * rng.standard_normal(30); assert y.min() > 0
T = trees(X); C = {t: value(t, X) for t in T}; G = [(top, S) for K in range(3) for S in itertools.combinations(sorted(T, key=repr), K) for top in (0, 1)]
own = {g: log_evidence(g[0], np.column_stack([np.ones(len(y))] + [C[t] for t in g[1]]), y) + log_prior(*g, 2) for g in G}; prob = lambda d: dict(zip(d, np.exp(np.array(list(d.values())) - logsumexp(list(d.values())))))
# ================ B. the package
sys.path.insert(0, sys.argv[1]); import infer, model
m = model.Model(X, y); theirs = {g: m.score(*g).lp for g in G}; shift = theirs[0, ()] - own[0, ()]  # log p(y) without trees and the 4 / 5 for top 0: the same for every graph
ok = [g for g in G if np.isfinite(own[g]) or np.isfinite(theirs[g])]; d = {g: abs(theirs[g] - shift - own[g]) if np.isfinite(own[g]) and np.isfinite(theirs[g]) else np.inf for g in ok}; rank = lambda s: sorted(ok, key=lambda g: -s[g])[:1000]
print(f"{len(T)} trees, {len(G)} graphs, {len(ok)} with a posterior"); print("| check | result |\n|---|---|")
for top in (0, 1): e = [d[g] for g in ok if g[0] == top]; print(f"| score, top {top}: graphs / largest difference / above 1e-8 | {len(e)} / {max(e):.1e} / {sum(v > 1e-8 for v in e)} |")
ptr = {g: abs(theirs[g] - shift - own[g] + log(2) * (length(g[1], 2, True) - length(g[1], 2))) for g in ok if np.isfinite(d[g])}; print(f"| the same with pointers priced as in the package: largest / above 1e-8 | {max(ptr.values()):.1e} / {sum(v > 1e-8 for v in ptr.values())} |")
print(f"| prior mass of the enumerated graphs, definition / pointers as in the package | {' / '.join(f'{sum(4 / 5 * np.exp(log_prior(*g, 2) - extra * log(2) * (length(g[1], 2, True) - length(g[1], 2))) for g in G):.9f}' for extra in (0, 1))} |")
print(f"| the 1,000 best graphs in the same order (graphs with equal scores may swap) | {max(abs(own[a] - own[b]) for a, b in zip(rank(own), rank(theirs))) < 1e-8} |")
P = prob({g: own[g] for g in ok if np.isfinite(own[g])}); best = max(P, key=P.get); f, _ = infer.fast(X, y, seed=0); F1 = max(f.finite(), key=lambda s: s.lp); key = (F1.top, F1.trees)
print(f"| best graph, enumerated ({P[best]:.3f}) | {best} |\n| the search returns | {key}, score minus the enumerated best {F1.lp - shift - own[best]:+.4f} |")
# the chains alone: Metropolis steps, no regression move; among the enumerated graphs their visits must have the exact shares
c = infer.Model(X, y); tr = infer.run(c, 8, (1.,), int(sys.argv[2]) if sys.argv[2:] else 20000, 5, vs=None); H = collections.Counter((s.top, s.trees) for t in tr for s in t[len(t) // 5:]); n = sum(H.values()); A = {g: H[g] for g in P if H[g]}; nA = sum(A.values())
half = [collections.Counter((s.top, s.trees) for t in tr[i::2] for s in t[len(t) // 5:]) for i in (0, 1)]; share = lambda h, g: h[g] / max(1, sum(h[q] for q in P))
no = [g for g in P if c.state(g[0], [(t, None) for t in g[1]]).lp == -np.inf]; print(f"| chains: visits / at enumerated graphs / enumerated graphs the sampler does not count as states (their probability) | {n} / {nA / n:.3f} / {len(no)} ({sum(P[g] for g in no):.4f}) |")
print("\n| graph | exact probability | visited share | even / odd chains |\n|---|---|---|---|"); [print(f"| {g} | {P[g]:.4f} | {share(H, g):.4f} | {share(half[0], g):.4f} / {share(half[1], g):.4f} |") for g in sorted(P, key=P.get)[:-13:-1]]
print(f"\nlargest difference of a share: {max(abs(P[g] - share(H, g)) for g in P):.4f}; total variation: {sum(abs(P[g] - share(H, g)) for g in P) / 2:.4f}")
