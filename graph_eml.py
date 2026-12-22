"""ONE model (v2): posterior over EML graphs  p(G | y, noise) ∝ 2^-bits(G) p(y | G, noise).
  G = (top, S):  mu = a + sum_{k in S} b_k root_k   (top = 0)   or   mu = eml(a + sum b_k root_k, 1) = exp(.)   (top = 1: one more EML node, 2 bits)
  root = tree over x_j with node types U, B (proven EML subgraphs, chosen BITS), sc = c*., sh = c + .  (c: free real, or a rational at rat_bits)
  S is a SET of canonical trees (commutative arguments sorted); a subgraph used twice costs a pointer (DAG price).
  Prior: log2 p(G) = log2 K! - (K + 1) - bits(S) - 2 top   (K ~ Geometric(1/2), roots i.i.d. 2^-bits as a set = the BB(1, M) inclusion prior
  over a base measure 2^-bits as M -> inf; on K leaves out of p it is BB(1, p) up to O(K^2 / p)).
  Noise is SET per run: normal N(mu, sigma) | lognormal LogN(ln mu, sigma) | poisson Poisson(mu).
  Evidence: a, b, sigma collapsed under Zellner's g-prior (g = N) in closed form when the mean is linear (normal + top 0, lognormal + top 1);
  otherwise Gauss-Newton (LM) from a working-LS start + Laplace with the same unit-information charge: 1/2 log N per b_k and per free constant.
Inference (MH on this exact target; fast scores only build proposals and starts): informed add / delete / swap over a screened pool, block moves,
  deep (informed contexts around any subtree), unary / exp wrap, tempering, chains; fast() = adaptive depth with early stop. notes/graph_v2.md, notes/fast_path.md."""
import numpy as np, functools, time; from collections import Counter; from math import log, lgamma, comb; from types import SimpleNamespace as NS; from fractions import Fraction
from scipy.optimize import least_squares; from scipy.special import xlogy, gammaln, logsumexp
np.seterr(all="ignore"); LN2, INF = log(2), np.inf
BITS = dict(eml=1, add=2, mul=2, sub=2.5, div=2.5, sq=2.5, inv=3, sqrt=3, cube=4, exp=2, ln=2, sin=3.5, cos=3.5, neg=4, sc=2, sh=2)
U = dict(sq=lambda a: a * a, cube=lambda a: a ** 3, sqrt=np.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=np.exp, ln=np.log, sin=np.sin, cos=np.cos)
B = dict(add=np.add, sub=np.subtract, mul=np.multiply, div=np.divide, eml=lambda a, b: np.exp(a) - np.log(b))
COMM, RANK, ROWS = ("add", "mul"), 1e-5, 500  # ROWS: data rows used to screen the pool and to pre-fit its constants (proposals only)
ZOP = sum(2. ** -b for b in BITS.values()); LZ = np.log2(1.25 + ZOP); CF, CR, NST = np.log2(4 / 3), 2 + np.log2(1.061), 4
# Kraft: per node, leaves x_j 1/2 + '1' 1/4 + pointers <= 1/2 + ops ZOP, all / 2^LZ; a constant is free (3/4, CF bits) or rational (1/4, CR + rat_bits; sum_r 2^-rat_bits <= 1.061); NST starts per fit
MOVES = dict(informed=.45, block=.25, wrap=.1, deep=.04)
rat_bits = lambda r: 1 + 2 * np.log2(float(abs(Fraction(r).numerator)) + 1) + 2 * np.log2(float(Fraction(r).denominator))
kids = lambda e: [c for c in e[1:] if isinstance(c, tuple)]
free = lambda e: e[0] in ("sc", "sh") and len(e) == 2
def skel(e): return e if e[0] in ("x", "1") else (e[0], *[skel(c) for c in kids(e)])  # structure with every constant freed
def nth(e): return free(e) + sum(nth(c) for c in kids(e))
def canon(e): return e if e[0] in ("x", "1") else (e[0], *(sorted(a, key=repr) if e[0] in COMM else a)) if (a := [canon(c) if isinstance(c, tuple) else c for c in e[1:]]) else e
def bits(trees, p):  # description length of the DAG under the Kraft-normalised code (+LZ per symbol); a constant-free subgraph seen before costs a pointer
    seen = set()
    def b(e):
        if e[0] in ("x", "1"): return LZ + (1 + np.log2(p) if e[0] == "x" else 2.)
        if e in seen: return LZ + 1 + np.log2(len(seen))
        if not nth(e): seen.add(e)
        return LZ + BITS[e[0]] + (0 if e[0] not in ("sc", "sh") else CF if len(e) == 2 else CR + rat_bits(e[2])) + sum(b(c) for c in kids(e))
    return sum(b(e) for e in trees)
# Monomials (total degree <= MD, positive powers) are one unit with one canonical tree; GROUP: a second code for the monomial roots of S as a set (notes/core_poly.md), mixed 1/2 : 1/2 with the per-tree code:
#   d active inputs uniform on 0..p, which ones 1 / C(p, d), highest degree D ~ PD; D = 1: exactly those d leaves; else per degree g <= D: size k_g uniform on 0..n_g, which ones 1 / C(n_g, k_g), n_g = C(d + g - 1, g)
MD, PD, GROUP = 4, (.5, .25, .125, .125), bool(__import__('os').environ.get('GROUP'))  # off by default: a proposal
lcomb = lambda n, k: lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
@functools.lru_cache(maxsize=200000)
def mono(e):  # sorted ((input, power != 0), ..) of a product of powers of inputs, else None
    if e[0] == "x": return ((e[1], 1),)
    if e[0] not in ("mul", "div", "sq", "cube", "inv") or None in (a := [mono(c) for c in e[1:]]): return None
    c = Counter(); [c.update({j: k * w}) for m, w in zip(a, dict(sq=(2,), cube=(3,), inv=(-1,), mul=(1, 1), div=(1, -1))[e[0]]) for j, k in m]; return tuple(sorted((j, k) for j, k in c.items() if k))
low = lambda m: bool(m) and all(k > 0 for _, k in m) and sum(k for _, k in m) <= MD
def mtree(m):  # its canonical tree
    f = [{1: ("x", j), 2: ("sq", ("x", j)), 3: ("cube", ("x", j)), 4: ("sq", ("sq", ("x", j)))}[k] for j, k in m]; return canon(functools.reduce(lambda a, b: ("mul", a, b), f))
def norm(e): m = mono(e); return mtree(m) if low(m) else canon(e)
@functools.lru_cache(maxsize=200000)
def glp(p, d, k):  # log prob of a set of monomials with d active inputs and k[g - 1] members of degree g
    if d == 0: return -log(p + 1)
    D = max(g for g in range(1, MD + 1) if k[g - 1]); v = log(PD[D - 1]) - log(p + 1) - lcomb(p, d); ns = [comb(d + g - 1, g) for g in range(1, D + 1)]
    return v if D == 1 else v - sum(log(n + 1) + lcomb(n, a) for n, a in zip(ns, k))
def gstat(ms): k = [0] * MD; [k.__setitem__(g - 1, k[g - 1] + 1) for m in ms for g in [sum(a for _, a in m)]]; return frozenset(j for m in ms for j, _ in m), tuple(k)
@functools.lru_cache(maxsize=200000)
def gmono(e): m = mono(e); return m if low(m) and mtree(m) == e else None  # canonical trees only: the others are coded one by one
def laurent(m):  # tree of a product of powers ((input, power != 0), ..)
    f = [mtree([(j, abs(k)) for j, k in m if k * g > 0]) if any(k * g > 0 for _, k in m) else None for g in (1, -1)]; return f[0] if not f[1] else ("div", *f) if f[0] else ("inv", f[1])
@functools.lru_cache(maxsize=200000)
def bits1(e, p): return float(bits([e], p))
def ev(e, X, th):  # th: iterator over the free constants, depth first, a node's own constant before its child's
    o = e[0]
    if o in ("x", "1"): return X[:, e[1]] if o == "x" else np.ones(len(X))
    if o in ("sc", "sh"): c = float(e[2]) if len(e) > 2 else next(th); v = ev(e[1], X, th); return c * v if o == "sc" else c + v
    if o in U: return U[o](ev(e[1], X, th))
    a = ev(e[1], X, th); return B[o](a, ev(e[2], X, th))
def show(e, th=None):
    if e[0] in ("x", "1"): return f"x{e[1] + 1}" if e[0] == "x" else "1"
    if e[0] in ("sc", "sh"): c = str(e[2]) if len(e) > 2 else "c" if th is None else f"{next(th):.4g}"; return f"{c}{'*' if e[0] == 'sc' else ' + '}{show(e[1], th)}" if e[0] == "sc" else f"({c} + {show(e[1], th)})"
    return f"{e[0]}({', '.join(show(c, th) for c in e[1:])})"
def nodes(e, path=()): return [path] + [q for i, c in enumerate(e[1:], 1) if isinstance(c, tuple) for q in nodes(c, path + (i,))]
def sub(e, path, new=None): return (e if new is None else new) if not path else sub(e[path[0]], path[1:]) if new is None else (*e[:path[0]], sub(e[path[0]], path[1:], new), *e[path[0] + 1:])
def sample(rng, w):
    assert not np.isnan(w).any() and np.isfinite(w).any(), w
    c = np.cumsum(np.exp(w - w.max())); return min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), len(w) - 1)
def variants(e, X, ctx=None, cap=16, memo=None):
    """[(values, theta)]: every free constant of e on a small grid chosen by its context (frequency under sin / cos, rate under exp, shift keeping the argument positive)."""
    o = e[0]; memo = {} if memo is None else memo; rec = lambda c, ctx: variants(c, X, ctx, cap, memo)
    if (e, ctx) in memo: return memo[e, ctx]
    if o in ("x", "1"): out = [(ev(e, X, None), ())]
    elif o in B: out = [(B[o](a, b), ta + tb) for a, ta in rec(e[1], o) for b, tb in rec(e[2], o)]
    elif not free(e): out = [(U[o](v) if o in U else float(e[2]) * v if o == "sc" else float(e[2]) + v, th) for v, th in rec(e[1], o)]
    else:
        out = []
        for v, th in rec(e[1], ctx):
            r, m, lo = np.ptp(v) + 1e-12, np.abs(v).mean() + 1e-12, v.min()
            cs = [k * m for k in (.01, .03, .1, .2, .3, .5, 1, 2, 3, 10)] + [-k * lo for k in (.3, .6, .9, .97) if lo > 0] if o == "sh" else \
                np.arange(.25, 8.01, .25) * np.pi / r if ctx in ("sin", "cos") else [s * k / r for s in (1, -1) for k in (.25, .5, 1, 2, 4, 8)] if ctx == "exp" else [s * k for s in (1, -1) for k in (.1, .3, 1, 3)]
            out += [(c * v, (c, *th)) if o == "sc" else (c + v, (c, *th)) for c in cs if o == "sc" or lo + c > 0]
    out = [(v, th) for v, th in out if np.abs(v).max() < 1e12]  # (nan compares False)
    memo[e, ctx] = out if len(out) <= cap else [out[i] for i in sorted(np.random.default_rng(len(out)).choice(len(out), cap, replace=False))]; return memo[e, ctx]
def grammar(vs, level):
    """Shallow trees from the graph's own node types over variables vs. level -1: leaves; 0: unary + products; 1: depth 1; 2: depth 2; levels 1, 2 add ln(.), ln(. + c) and 1 / (. + c) on top."""
    L0 = [("x", j) for j in vs]; C0 = [("sc", a) for a in L0]; A = ("add", "sub", "mul", "div")
    pair = lambda b, P, Q: [(b, a, c) for a in P for c in Q if (repr(a) < repr(c) if b in COMM else a != c)]
    if level < 0: return L0 + (pair("mul", L0, L0) + [mtree(((j, k),)) for j in vs for k in (2, 3, 4)] if level > -1 else [])  # -1: leaves; LIN = -.5: leaves + pairwise products + powers
    L1u = [(u, a) for u in U for a in L0] + [(u, c) for u in ("sin", "cos", "exp") for c in C0]
    if level == 0: return L0 + L1u + pair("mul", L0, L0)
    L1 = L1u + [e for b in A for e in pair(b, L0, L0)] + [("add", a, c) for a in L0 for c in C0 if a != c[1]]; G = L0 + L1
    if level == 2:
        G = G + [(u, a) for u in U for a in L1 if not (u in ("exp", "ln") and a[0] in ("exp", "ln"))] + [e for b in A for e in pair(b, L1u, L1u)] \
            + [(b, a, f) for b in A for a in L0 + C0 for f in L1 if not (a[0] == "sc" and b in ("mul", "div"))] + [("div", f, a) for a in L0 for f in L1]
    G = G + [("ln", g) for g in G if g[0] != "exp"] + [(w, ("sh", g)) for w in ("ln", "inv") for g in G]
    return [e for e in dict.fromkeys(map(norm, G)) if nth(e) <= 2]
def fkey(v):  # fingerprint of a column up to a + b * column (None: constant or not finite)
    f = v - v.mean(); m = f[np.argmax(np.abs(f))]; return np.round(f / m, 7).tobytes() if np.isfinite(v).all() and abs(m) > 1e-9 * (1 + np.abs(v).max()) else None
def library(X, vs, level, cap): return _lib(X.tobytes(), X.shape, tuple(vs), level, cap)  # memo: the pool depends on X only, so every noise model of one data set shares it
@functools.lru_cache(maxsize=2)
def _lib(Xb, shape, vs, level, cap):
    """Grammar trees x constant grids, deduped up to a + b * column on 48 points -> [(tree, theta, None, bits)] (no columns: build re-evaluates them), {fingerprint: tree}, points"""
    X = np.frombuffer(Xb).reshape(shape); N, p = shape; P = np.r_[X, np.random.default_rng(0).uniform(X.min(0), X.max(0), (16, p))]; keep = {}; fp = np.r_[:min(N, 32), N:N + 16]
    for b, e in sorted(((bits([e], p), e) for e in grammar(vs, level)), key=lambda t: t[0]):
        for v, th in variants(e, P, None, cap, {}):  # a memo per tree: one shared across trees holds every subtree column (GBs at N >= 1000)
            if (k := fkey(v[fp])) is not None: keep.setdefault(k, (e, th, None, b))
    return list(keep.values()), {k: l[0] for k, l in keep.items() if not l[1]}, P[fp]
UNITS = True
def units(s, r, Q, n=60, rows=200):
    """Monomials as units: every product of up to 3 (p > 50: 2) different inputs to the powers -2, -1, 1, 2 (negative ones only for inputs without a sign change), scored by its gain on r next to the columns Q (both on <= rows points) -> the n best trees."""
    ix = np.linspace(0, s.N - 1, min(s.N, rows)).astype(int); X, p = s.X[ix], s.p; Q = np.linalg.qr(np.c_[np.ones(len(ix)), Q[ix]])[0]; r = r[ix] - Q @ (Q.T @ r[ix]); lab = [(j, a) for j in range(p) for a in (1, 2, -1, -2) if a > 0 or s.X[:, j].min() * s.X[:, j].max() > 0] + [(p, 0)]
    F = np.array([X[:, j] ** float(a) if a else np.ones(len(ix)) for j, a in lab]); F /= np.sqrt((F * F).mean(1))[:, None]; J = np.array([j for j, _ in lab]); a, b = np.nonzero((J[:, None] < J) & (J[:, None] < p)) if p <= 50 else (np.full(len(J) - 1, len(J) - 1), np.arange(len(J) - 1)); P = F[a] * F[b]  # p > 50: pairs only
    c, d2 = (P * r) @ F.T, (P * P) @ (F * F).T; d = d2 - sum(((P * q) @ F.T) ** 2 for q in Q.T); g = np.where((d > 1e-6 * d2) & ((J > J[b][:, None]) | (J == p)), c * c / d, 0.); top = np.argpartition(-g, min(4 * n, g.size - 1), axis=None)[:4 * n]; i, k = np.unravel_index(top[np.argsort(-g.ravel()[top])], g.shape)
    return list(dict.fromkeys(laurent(tuple(lab[f] for f in (a[x], b[x], z) if lab[f][1])) for x, z in zip(i, k) if g[x, z] > 0))[:n]
def factors(s, ents, vs, chunks, n=60):
    """Products x_j^a * (library tree), a in +-{1, 2, 3}, scored next to a linear term in EVERY input (projected out, so its fitted slope never has to be guessed) -> the n best (tree, theta)."""
    W, p = s.W[0], s.p; L = np.linalg.qr(np.c_[np.ones(s.N), s.X[:, vs]] * W.sw[:, None])[0]; r = W.tc - L @ (L.T @ W.tc); R0, Z = W.zz - r @ r, np.c_[r, L]
    M = [(o, u) for j in vs for x in [("x", j)] for u in (x, ("sq", x), ("cube", x)) for o in ("mul", "div")]; H = [W.sw * ev(u, s.X, None) ** (1 if o == "mul" else -1) for o, u in M]
    def gain(F, F2, h): D = F @ (h[:, None] * Z); d2 = F2 @ (h * h); d = d2 - (D[:, 1:] ** 2).sum(1); return np.where(d > 1e-6 * d2, D[:, 0] ** 2 / d, 0)
    g = np.concatenate([np.stack([gain(F, F * F, h) for h in H], 1) for F in chunks]); g = np.nan_to_num(s.pre(0, R0 + g, len(vs) + 1 + np.array([[len(l[1])] for l in ents])) - LN2 * (np.array([[l[3]] for l in ents]) + [bits([u], p) for _, u in M]), nan=-INF); new = {}
    for i, j in (divmod(int(k), len(M)) for k in np.argsort(-g, axis=None)[:3000]):
        (o, u), (e, th) = M[j], ents[i][:2]; e = canon((o, u, e) if o == "mul" else (o, e, u)); new.setdefault(e if th else s.rep.get(fkey(ev(e, s.Pf, None)), e), th)
    return list(new.items())[:n]
class State:
    def __init__(s, top, trees, lev, lpr, v): s.top, s.trees, s.lev, s.lpr, s.v, s.lp = top, trees, lev, lpr, v, lev + lpr
    def items(s):  # [(tree, its fitted constants)]
        i = np.cumsum([1 + len(s.trees)] + [nth(e) for e in s.trees]); return [(e, tuple(s.v[i[k]:i[k + 1]])) for k, e in enumerate(s.trees)]
class Model:
    def __init__(s, X, y, noise="normal"):
        s.X, s.y, s.noise, s.cache, s.th0, s.rep, s.t_end, s.max_gb = X, np.asarray(y, float), noise, {}, {}, {}, INF, 8; s.N, s.p = N, p = X.shape  # t_end: wall-clock deadline; max_gb: memory the deep move may plan for
        assert noise in ("normal", "lognormal", "poisson") and (noise == "normal" or y.min() >= (noise == "lognormal") * 1e-300)
        s.z = np.log(s.y) if noise == "lognormal" else s.y; zc = s.z - s.z.mean(); s.zz = zc @ zc; s.big = 1e3 * np.sqrt(s.zz)
        s.c0 = np.sum(xlogy(s.y, s.y) - s.y - gammaln(s.y + 1)) if noise == "poisson" else \
            lgamma((N - 1) / 2) - (N - 1) / 2 * np.log(np.pi * s.zz) - np.log(N) / 2 - (np.log(s.y).sum() if noise == "lognormal" else 0)
    # ---------------- exact target: log evidence of a structure (closed form or LM + Laplace), log prior, cache
    def work(s, top, mu=None):  # IRLS weights and working response around a pilot mean (default: y itself): there the mean is linear; fast scores, LM starts
        y = s.y; m = np.maximum(y if mu is None else mu, 1e-6 * np.abs(y).max()) if s.noise == "normal" else (y + .5 * (s.noise == "poisson") if mu is None else mu)
        return {("normal", 0): (1 + 0 * y, y), ("normal", 1): (m * m, np.log(m) + (y - m) / m), ("lognormal", 0): (m ** -2., m * (1 + s.z - np.log(m))),
                ("lognormal", 1): (1 + 0 * y, s.z), ("poisson", 0): (1 / m, y), ("poisson", 1): (m, np.log(m) + (y - m) / m)}[s.noise, top]
    def res(s, top, eta):
        mu = np.exp(np.minimum(eta, 700)) if top else eta
        r = s.y - mu if s.noise == "normal" else s.z - (eta if top else np.log(mu)) if s.noise == "lognormal" else np.sign(s.y - mu) * np.sqrt(2 * (xlogy(s.y, s.y / mu) - s.y + mu))
        return np.where(np.isfinite(r), r, s.big)
    def lev(s, rss, d):  # d = number of collapsed reals besides the intercept (b's + free constants)
        if s.noise == "poisson": return s.c0 - rss / 2 - (d + 1) / 2 * np.log(s.N)
        return s.c0 + (s.N - 1 - d) / 2 * np.log1p(s.N) - (s.N - 1) / 2 * np.log1p(s.N * rss / s.zz)
    def design(s, trees, th, X=None): it = iter(th); X = s.X if X is None else X; return np.column_stack([np.ones(len(X))] + [ev(e, X, it) for e in trees])
    def fit(s, top, trees, th0, tol=1e-9):  # -> log evidence, v = (a, b, theta), Jacobian of the residuals at v
        K, n = len(trees), len(th0); nt = [nth(e) for e in trees]; cut = np.cumsum([0] + nt); D = s.design(trees, th0); own = np.repeat(range(K), nt); at = [np.array(th0, float)]
        if not (np.isfinite(D).all() and np.abs(D).max() < 1e12): return -INF, None, None
        def des(th):  # D is kept at the last constants asked for (f and jac meet at the same point); only the columns with free constants change
            if not np.array_equal(th, at[0]):
                for k in set(own): D[:, 1 + k] = ev(trees[k], s.X, iter(th[cut[k]:cut[k + 1]]))
                at[0] = th.copy()
            return D
        f = lambda v: s.res(top, des(v[1 + K:]) @ v[:1 + K])
        def jac(v):  # d res / d eta elementwise by a difference; linear part exact; one evaluation of its own tree per free constant
            c, th = v[:1 + K], v[1 + K:]; eta = des(th) @ c; h = 1e-7 * (1 + np.abs(eta)); g = (s.res(top, eta + h) - s.res(top, eta)) / h; J = np.empty((s.N, len(v))); J[:, :1 + K] = g[:, None] * D
            for i, k in enumerate(own): t2 = th[cut[k]:cut[k + 1]].copy(); hi = 1e-7 * (1 + abs(th[i])); t2[i - cut[k]] += hi; d = D[:, 1 + k].copy(); D[:, 1 + k] = ev(trees[k], s.X, iter(t2)); J[:, 1 + K + i] = g * (D @ c - eta) / hi; D[:, 1 + k] = d
            return J
        w, t = s.work(top); sw = np.sqrt(w); v = np.r_[np.linalg.lstsq(D * sw[:, None], t * sw, rcond=None)[0], th0]
        if n or (s.noise, top) not in (("normal", 0), ("lognormal", 1)): v = least_squares(f, v, jac, method="lm", xtol=tol, ftol=tol, gtol=tol, max_nfev=(40 if tol > 1e-12 else 400) * (len(v) + 1)).x
        rr, J = f(v), jac(v); nJ = np.linalg.norm(J, axis=0)
        if not (np.isfinite(J).all() and (nJ > 0).all() and (np.abs(rr) < s.big).all()): return -INF, v, J
        sv = np.linalg.svd(J / nJ, compute_uv=False); return (s.lev(rr @ rr, K + n) if sv[-1] > RANK * sv[0] else -INF), v, J
    def lprior(s, top, trees):  # trees: sorted tuple (a multiset: a tree with free constants may repeat)
        old = lambda ts: lgamma(len(ts) + 1) - sum(lgamma(ts.count(e) + 1) for e in set(ts)) - LN2 * (len(ts) + 1 + bits(ts, s.p)); v = old(trees); ms = [m for e in trees if (m := gmono(e))]
        if GROUP: A, k = gstat(ms); assert len(set(ms)) == len(ms) or len(set(trees)) < len(trees)
        if GROUP and len(set(ms)) == len(ms): v = np.logaddexp(v, glp(s.p, len(A), k) + old([e for e in trees if not gmono(e)])) - LN2
        return v - LN2 * (2 * top + np.log2(1.25))  # top: 4/5 and 1/5
    def pri(s, trees):  # fast log prior (up to a constant shared by all sets) of trees and of trees + each pool tree; bits per tree (no pointers)
        b1 = [bits1(e, s.p) for e in trees]; K, B = len(trees), LN2 * sum(b1); one = lambda K, B: gammaln(K + 1) - LN2 * K - B; a0, a = one(K, B), one(K + 1, B + LN2 * s.bT)
        if not GROUP: return a0, a
        ms = [m for e in trees if (m := gmono(e))]; R = [e for e in trees if not gmono(e)]; A, k = gstat(ms); d, K2, B2 = len(A), len(R), LN2 * sum(b for b, e in zip(b1, trees) if not gmono(e)); g0 = glp(s.p, d, k)
        if A not in s.nv: q = np.ones(s.p, int); q[list(A)] = 0; s.nv[A] = s.pvar @ q
        nv = s.nv[A]; G = np.full((MD + 1, MD + 1), g0)
        for g in range(1, MD + 1):
            for n in range(min(g, s.p - d) + 1):
                if d + n: k2 = list(k); k2[g - 1] += 1; G[g, n] = glp(s.p, d + n, tuple(k2)) if k2[g - 1] <= comb(d + n + g - 1, g) else -INF
        b = np.where(s.pdeg > 0, G[s.pdeg, nv] + one(K2, B2), g0 + one(K2 + 1, B2 + LN2 * s.bT)); return np.logaddexp(a0, g0 + one(K2, B2)), np.logaddexp(a, b)
    def now(s, st): D = s.design(st.trees, st.v[1 + len(st.trees):]); return np.c_[s.res(st.top, D @ st.v[:D.shape[1]]), D[:, 1:]]  # residual of a state and its root columns
    def init(s, e, k=0):  # k-th start for the constants of a tree: its grid variants ranked by correlation with the response (cyclic)
        if e not in s.th0:
            V = variants(e, s.X) if nth(e) else [(None, ())]; c = [abs(np.corrcoef(v, s.z)[0, 1]) if np.ptp(v) > 0 else 0 for v, _ in V] if nth(e) else [0]
            s.th0[e] = [V[i][1] for i in np.argsort(-np.array(c), kind="stable")]
        return s.th0[e][k % len(s.th0[e])] if s.th0[e] else None
    def state(s, top, items):
        """Cached exact log posterior of a structure (a function of the structure only: NST fixed starts, start d puts copy j at grid variant d + 4 j; passed constants unused)."""
        trees = tuple(sorted((e for e, _ in items), key=repr)); k = (top, trees)
        if k not in s.cache and (time.time() < s.t_end or not trees):  # past the deadline nothing new is fitted (the constant model excepted): an unscored structure is a -inf state, not cached
            ok = 1 + len(trees) + sum(map(nth, trees)) < s.N and all(norm(e) == e and (nth(e) or not s.rep or s.rep.get(fkey(ev(e, s.Pf, None)), e) == e) for e in trees); lev, v = -INF, None  # one tree per affine class: a constant-free root equal (up to a + b *) to a cheaper library tree is not a state
            for d in range((NST if any(map(nth, trees)) else 1) if ok else 0):
                th0 = [s.init(e, d + 4 * trees[:i].count(e)) for i, e in enumerate(trees)]; l2, v2, _ = s.fit(top, trees, np.array([t for th in th0 for t in th], float)) if None not in th0 else (-INF, None, None)
                if l2 > lev or v is None: lev, v = l2, v2
            s.cache[k] = State(top, trees, lev, s.lprior(top, trees), v)
        return s.cache.get(k) or State(top, trees, -INF, 0., None)
    def polish(s, st):  # greedy on exact scores: replace a free constant by a nearby small rational, or drop its node (then use the class representative)
        rep = lambda e: e if nth(e) else s.rep.get(fkey(ev(e, s.Pf, None)), norm(e))
        while True:
            best, it = st, st.items()
            for k, (e, th) in enumerate(it):
                for i, q in enumerate([q for q in nodes(e) if free(sub(e, q))]):
                    R = [r for r in {Fraction(round(th[i] * d), d) for d in (1, 2, 3, 4)} - {0} if abs(r - th[i]) < .05 * abs(th[i])]
                    for e2 in [sub(e, q, (*sub(e, q), r)) for r in R] + [sub(e, q, sub(e, q)[1])]:
                        c = s.state(st.top, [x if j != k else (rep(canon(e2)), th[:i] + th[i + 1:] if rep(canon(e2)) == e2 else None) for j, x in enumerate(it)]); best = max(best, c, key=lambda x: x.lp)
            if best is st: return st
            st = best
    def cen(s, t, F): W = s.W[t]; return (F - (F @ W.wm)[..., None]) * W.sw
    def pre(s, t, R, d):  # fast log evidence (up to a constant) from the explained working sum of squares R
        if s.noise == "poisson": return -(s.W[t].zz - R) / 2 - d / 2 * np.log(s.N)
        return (s.N - 1 - d) / 2 * np.log1p(s.N) - (s.N - 1) / 2 * np.log1p(s.N * np.maximum(1 - R / s.W[t].zz, 1e-15))
    def build(s, vs=None, level=None, keep=None, T=600, res=(), lite=False):  # res: extra residuals to screen against (stage 2: the chains' current fits); lite: pool + Grams only
        if time.time() > s.t_end and "pt" in s.__dict__: return  # past the deadline the pool that exists is kept
        p = s.p; vs = list(range(p)) if vs is None else list(vs); level = (2 if len(vs) <= 4 else 1 if len(vs) <= 12 else 0) if level is None else level; keep = keep or (600 if p <= 2 else 900)
        ents, rep, s.Pf = library(s.X, vs, level, 48 if p <= 2 else 16); s.rep = rep | s.rep; ents = ents + [(("x", j), (), s.X[:, j], 1 + np.log2(p)) for j in range(p) if j not in vs]
        new = set()
        for r in [q[:, 0] for q in res]:  # pairwise products over ALL inputs screened against each residual on <= 200 rows (an interaction may carry no main effect): the best 100 join the pool
            Z = s.X[:200] - s.X[:200].mean(0); C = (Z.T @ (Z * r[:200, None])) ** 2 / ((Z * Z).T @ (Z * Z) + 1e-300); C[np.tril_indices(p, -1)] = 0
            ents += [(e, (), ev(e, s.X, None), bits([e], p)) for i in np.argsort(-C.ravel())[:100] if (e := norm(("mul", ("x", int(i // p)), ("x", int(i % p))))) and not any(l[0] == e for l in ents)]
        if UNITS and level > -1:  # monomials next to the current fit (res) and next to a linear term in every input
            have, K0 = {l[0] for l in ents}, [(r, s.X[:, []]) for r in [q[:, 0] for q in res] or [s.y]] + ([(s.y, s.X)] if 4 * p <= min(s.N, 200) else [])
            for e in dict.fromkeys(s.rep.get(fkey(ev(e, s.Pf, None)), e) for r, Q in K0 for e in units(s, r, Q)):
                if e not in have: ents.append((e, (), ev(e, s.X, None), bits([e], p))); new.add(e)
        s.tops, s.W, s.T = ((0, 1) if (s.y > 0).mean() > .5 else (0,)), {}, T; lb = np.array([l[3] for l in ents])  # exp top is only proposed when most of y is positive (its prior mass elsewhere is negligible)
        def space(t, mu=None, s=s): w, r = s.work(t, mu); W = NS(sw=np.sqrt(w), wm=w / w.sum()); W.tc = W.sw * (r - r @ W.wm); W.zz = W.tc @ W.tc; s.W[t] = W
        def gram(t): W = s.W[t]; W.Pc = s.cen(t, Phi[o]); W.G = W.Pc @ W.Pc.T; W.xy = W.Pc @ W.tc; W.gd = np.diag(W.G).copy()
        [space(t) for t in s.tops]; ix = np.sort(np.random.default_rng(0).choice(s.N, ROWS, replace=False)) if s.N > ROWS else slice(None); q = s
        if s.N > ROWS: q = Model(s.X[ix], s.y[ix], s.noise); q.W = {}; [space(t, s=q) for t in s.tops]
        sel = set(range(len(ents))) if len(ents) <= keep else set(np.argsort(lb, kind="stable")[:keep // 3].tolist()) | {i for i, l in enumerate(ents) if shallow(l[0]) or l[0] in new}
        col = lambda ix, s=s: np.array([ev(ents[i][0], s.X, iter(ents[i][1])) for i in ix]).reshape(len(ix), s.N)
        def An(t, F): A = q.cen(t, F); return A / (np.linalg.norm(A, axis=1)[:, None] + 1e-300)
        def scan(f, n=2 ** 22 // q.N + 1):  # f(top, normalised centred columns) per chunk of n entries, each chunk evaluated once (lazy map): memory O(n x N)
            R = [[f(t, An(t, F)) for t in s.tops] for F in map(lambda i: col(range(i, min(i + n, len(ents))), q), range(0, len(ents), n))]; return {t: np.concatenate([r[a] for r in R]) for a, t in enumerate(s.tops)}
        C0 = scan(lambda t, A: A @ q.W[t].tc) if len(ents) > keep else {}; Q = {}
        for t in C0:  # residuals after strong / cheap single columns
            r0, c0 = q.W[t].tc, C0[t]; J = [*np.argsort(-np.abs(c0))[:20], *np.argsort(lb, kind="stable")[:30]]; Q[t] = [r / np.linalg.norm(r) for r in [r0] + [r0 - c0[j] * a for j, a in zip(J, An(t, col(J, q)))] + [q.cen(t, r[ix, 0]) for r in res if t == 0]]
        S = scan(lambda t, A: np.max([np.abs(A @ q) for q in Q[t]], 0)) if len(ents) > keep else {}
        for t in S:  # screen: best |corr| with the working response and with residuals after strong / cheap single columns
            per, n = {}, 0
            for i in np.argsort(-(S[t] * np.sqrt(s.N) - LN2 * lb / 4)):
                per[ents[i][0]] = per.get(ents[i][0], 0) + 1
                if per[ents[i][0]] <= 4: sel.add(int(i)); n += 1
                if n >= keep // 3: break
        E = [(l[0], l[1], c, l[3]) for l, c in zip([ents[i] for i in sorted(sel)], col(sorted(sel)))]
        if level >= 1 and vs: E += [(e, th, ev(e, s.X, iter(th)), bits([e], p)) for e, th in factors(s, ents, vs, (col(range(i, min(i + 2 ** 22 // s.N, len(ents)))) for i in range(0, len(ents), 2 ** 22 // s.N)))]
        n0 = len(E)
        for t in () if lite else s.tops:  # one refined variant per tree with constants and top: the constants of its exact single-root fit (fast scores of singles become near exact)
            Pc = s.cen(t, np.array([l[2] for l in E[:n0]])); g = np.nan_to_num((Pc @ s.W[t].tc) ** 2 / (Pc ** 2).sum(1)); best = {}
            for i in np.argsort(g): best[E[i][0]] = i
            for e, i in best.items():
                if E[i][1] and np.isfinite((st := q.state(t, [(e, E[i][1])])).lev): th = tuple(st.v[2:]); E.append((e, th, ev(e, s.X, iter(th)), E[i][3]))
        E.sort(key=lambda l: repr(l[0])); Phi, lb = np.array([l[2] for l in E]), np.array([l[3] for l in E]); o = slice(None)
        s.pt = list(dict.fromkeys(l[0] for l in E)); s.tix = {e: j for j, e in enumerate(s.pt)}; s.tid = np.array([s.tix[l[0]] for l in E])
        s.starts = np.searchsorted(s.tid, np.arange(len(s.pt))); s.ends = np.r_[s.starts[1:], len(E)]
        s.pth, s.bE, s.nE = [l[1] for l in E], lb, np.array([len(l[1]) for l in E]); s.eix = {e: int(s.starts[j]) for e, j in s.tix.items() if not nth(e)}
        pm = [gmono(e) for e in s.pt]; s.bT, s.pdeg = lb[s.starts], np.array([sum(k for _, k in m) if m else 0 for m in pm]); s.nv, s.pvar = {}, np.zeros((len(s.pt), p), int); [s.pvar.__setitem__((i, j), 1) for i, m in enumerate(pm) if m for j, _ in m]
        s.I, best = {}, []
        if lite: return [gram(t) for t in s.tops]
        for t in s.tops:  # screen per top: fast scores of singles and pairs; second pass around the best exact fit (IRLS pilot); best entries rescored exactly
            for pas in (1,) if (s.noise, t) in (("normal", 0), ("lognormal", 1)) else (0, 1):
                gram(t); s.I[t] = I = s.tables(t, s.state(t, []), 1.); top = np.r_[np.argsort(-I[2])[:20], len(I[2]) + np.argsort(-I[3].ravel())[:20]]
                ex = [s.state(*s.dec(i, t)) for i in top]; b = max(ex, key=lambda st: st.lp); K = len(b.trees)
                eta = s.design(b.trees, b.v[1 + K:]) @ b.v[:1 + K] if np.isfinite(b.lp) else None  # refresh the pilot only if it fits well (IRLS is local)
                if pas == 0 and eta is not None and (r := s.res(t, eta)) @ r < .01 * s.zz * (1 if s.noise != "poisson" else s.N / s.zz): space(t, np.exp(np.minimum(eta, 700)) if t else eta)
            best += ex
        s.best = max(best + [s.state(0, [])] * int(time.time() > s.t_end), key=lambda st: st.lp)  # starting state: the best exactly scored screen entry over both tops
    def greedy(s, kmax):  # forward selection on the fast scores (top 0): the exact states along the path (initialisation only)
        st, path = s.state(0, []), []
        for _ in range(kmax):
            c, d = s.proj(0, st)[4:6]; g = np.nan_to_num(c * c / d, nan=-1.); g[np.isin(s.tid, [s.tix[e] for e in st.trees])] = -1; i = int(np.argmax(g)); st = s.state(0, st.items() + [(s.pt[s.tid[i]], s.pth[i])])
            if st.lev == -INF: break
            path.append(st)
        return path
    def proj(s, t, st):  # rank-1 statistics of every pool entry against the current roots (columns at their fitted constants)
        W, K = s.W[t], len(st.trees); ix = [s.eix.get(e, -1) for e in st.trees]
        if K and min(ix) >= 0: PF, A, fz = W.G[:, ix], W.G[np.ix_(ix, ix)], W.xy[ix]  # constant-free pool roots: Gram lookups
        else: Fc = s.cen(t, s.design(st.trees, st.v[1 + K:])[:, 1:].T); PF, A, fz = W.Pc @ Fc.T, Fc @ Fc.T, Fc @ W.tc
        Ai = np.linalg.inv(A); b = Ai @ fz; U = PF @ Ai; c = W.xy - PF @ b; d = W.gd - (U * PF).sum(1)
        return fz @ b, b, np.diag(Ai), U, c, np.where(d > 1e-8 * W.gd, d, np.nan), PF
    def nbr(s, st, beta):
        """Fast log scores of every neighbour: add a pool tree (nT), delete a pool root (Kp), swap a pool root for a pool tree (Kp x nT); best grid variant per tree."""
        t, K = st.top, len(st.trees); n0 = len(st.v) - 1 - K; R, b, ai, U, c, d, _ = s.proj(t, st); g = c * c / d; P0, P1 = s.pri(st.trees)
        kp = [k for k, e in enumerate(st.trees) if e in s.tix and st.trees.count(e) == 1]; nk = np.array([nth(st.trees[k]) for k in kp]); Pk = [s.pri(st.trees[:k] + st.trees[k + 1:]) for k in kp]
        PD0, PS = np.array([a for a, _ in Pk]), np.column_stack([a for _, a in Pk])[s.tid] if kp else np.zeros((len(s.tid), 0))
        add = beta * s.pre(t, R + g, K + 1 + n0 + s.nE) + P1[s.tid]
        dele = beta * s.pre(t, R - b[kp] ** 2 / ai[kp], K - 1 + n0 - nk) + PD0
        sw = beta * s.pre(t, R + g[:, None] - (b[kp] - U[:, kp] * (c / d)[:, None]) ** 2 / (ai[kp] + U[:, kp] ** 2 / d[:, None]), K + n0 + s.nE[:, None] - nk) + PS
        E = np.nan_to_num(np.c_[add, sw], nan=-INF); E[np.isin(s.tid, [s.tix[e] for e in st.trees if e in s.tix])] = -INF; Tm = np.maximum.reduceat(E, s.starts, 0)
        return np.r_[Tm[:, 0], np.nan_to_num(dele, nan=-INF), Tm[:, 1:].T.ravel()], beta * s.pre(t, R, K + n0) + P0, E, kp
    def tables(s, t, rest, beta):
        """Fast scores of every single tree (s1) and pair (s2) among the T best pool trees to join the roots `rest`. -> tree ids, entry ids, s1, s2"""
        K = len(rest.trees); n0 = len(rest.v) - 1 - K; R, b, ai, U, c, d, PF = s.proj(t, rest)
        P0, P1 = s.pri(rest.trees); P1 = P1[s.tid]; e1 = np.nan_to_num(beta * s.pre(t, R + c * c / d, K + 1 + n0 + s.nE) + P1, nan=-INF); e1[np.isin(s.tid, [s.tix[e] for e in rest.trees if e in s.tix])] = -INF
        m1 = np.maximum.reduceat(e1, s.starts); Tt = np.sort(np.argsort(-m1)[:s.T]); Tt = Tt[np.isfinite(m1[Tt])]; en = np.array([s.starts[j] + np.argmax(e1[s.starts[j]:s.ends[j]]) for j in Tt], int)
        C = s.W[t].G[np.ix_(en, en)] - U[en] @ PF[en].T; dg, cc = d[en], c[en]; den = np.outer(dg, dg) - C * C
        Ex = (np.outer(cc * cc, dg) + np.outer(dg, cc * cc) - 2 * np.outer(cc, cc) * C) / den; nb = s.nE[en][:, None] + s.nE[en], P1[en][:, None] + P1[en] - P0
        s2 = beta * s.pre(t, R + Ex, K + 2 + n0 + nb[0]) + nb[1]; s2[~(den > 1e-6 * np.outer(dg, dg)) | np.tri(len(en), dtype=bool)] = -INF
        return Tt, en, m1[Tt], np.nan_to_num(s2, nan=-INF)
    def climb(s, st, n=100, tries=3):  # best exact improvement among the `tries` best fast neighbours until there is none (starting states only)
        for _ in range(n):
            if time.time() > s.t_end: return st
            nb, _, E, kp = s.nbr(st, 1.); best = st
            for i in np.argsort(-nb)[:tries]:
                if np.isfinite(nb[i]): best = max(best, s.state(st.top, s.move(st, int(i), E, kp)[2]), key=lambda x: x.lp)
            if best is st: return st
            st = best
        return st
    def move(s, st, i, E, kp):  # neighbour i of nbr() -> (pool tree added, root removed, items)
        nT, Kp = len(s.pt), len(kp); j, col, out = (i, 0, None) if i < nT else (None, 0, kp[i - nT]) if i < nT + Kp else ((i - nT - Kp) % nT, 1 + (i - nT - Kp) // nT, kp[(i - nT - Kp) // nT])
        return j, out, [x for k, x in enumerate(st.items()) if k != out] + ([(s.pt[j], s.pth[s.starts[j] + int(np.argmax(E[s.starts[j]:s.ends[j], col]))])] if j is not None else [])
    def informed(s, ch):  # locally informed add / delete / swap over the pool (Barker weights of the fast scores)
        st, be = ch.st, ch.beta; nb, cur, E, kp = s.nbr(st, be); lw = -np.logaddexp(0, cur - nb); nT, Kp = len(s.pt), len(kp)
        if not np.isfinite(lw).any(): return
        i = sample(ch.rng, lw); j, out, new = s.move(st, i, E, kp)
        st2 = s.state(st.top, new)
        if st2.lev == -INF: return
        nb2, cur2, _, kp2 = s.nbr(st2, be); lw2 = -np.logaddexp(0, cur2 - nb2); jo = s.tix[st.trees[out]] if out is not None else None
        r2 = [st2.trees[k] for k in kp2].index(s.pt[j]) if j is not None else None; i2 = jo if j is None else nT + r2 if out is None else nT + len(kp2) + r2 * nT + jo
        ch.mh(st2, lw2[i2] - logsumexp(lw2) - lw[i] + logsumexp(lw))
    def block(s, ch):  # replace 2 pool roots by a pair, 1 by a pair (the root chosen ~ its size), or 2 by 1, drawn from the fast pair / single table given the other roots
        st = ch.st; r, z = [(2, 2), (1, 2), (2, 1)][ch.rng.integers(3)]; kp = lambda x: [k for k, e in enumerate(x.trees) if e in s.tix and x.trees.count(e) == 1]; P = kp(st)
        lc = lambda x, ks: log(len(nodes(x.trees[ks[0]])) / sum(len(nodes(x.trees[k])) for k in kp(x))) if len(ks) == 1 else -log(comb(len(kp(x)), 2))  # log prob of choosing these roots
        if len(P) < r: return
        out = [P[sample(ch.rng, np.log([len(nodes(st.trees[k])) for k in P]))]] if r == 1 else list(ch.rng.choice(P, 2, replace=False)); rest = s.state(st.top, [x for k, x in enumerate(st.items()) if k not in out])
        if rest.lev == -INF: return
        Tt, en, s1, s2 = s.tables(st.top, rest, ch.beta); pos = {int(j): a for a, j in enumerate(Tt)}; old = sorted(pos.get(s.tix[st.trees[k]], -1) for k in out)
        lq = lambda a: s1[a[0]] - logsumexp(s1) if len(a) == 1 else s2[a[0], a[1]] - logsumexp(s2); tab = s1 if z == 1 else s2.ravel()
        if old[0] < 0 or not np.isfinite(tab).any(): return
        i = sample(ch.rng, tab); new = [i] if z == 1 else sorted(divmod(i, len(Tt))); st2 = s.state(st.top, rest.items() + [(s.pt[Tt[a]], s.pth[en[a]]) for a in new])
        if st2.lev > -INF: ch.mh(st2, lq(old) - lq(new) + lc(st2, [st2.trees.index(s.pt[Tt[a]]) for a in new]) - lc(st, out))
    def dec(s, i, t):  # index into top t's screen tables (singles, then pairs) -> (top, items)
        Tt, en, _, _ = s.I[t]; return t, [(s.pt[Tt[a]], s.pth[en[a]]) for a in ([i] if i < len(Tt) else divmod(i - len(Tt), len(Tt)))]
    def wrap(s, ch):  # wrap / unwrap the output in the exp node (top), or any node of a root in a unary node (U, or c * . / c + . with a free constant)
        st, rng = ch.st, ch.rng; K = len(st.trees); k, up = int(rng.integers(K + 1)), rng.random() < .5; W = [*U, "sc", "sh"]
        if k == K: return ch.mh(s.state(1 - st.top, st.items()), 0.) if up != st.top and 1 - st.top in s.tops else None
        e = st.trees[k]; un = lambda e: [q for q in nodes(e) if sub(e, q)[0] in U or free(sub(e, q))]; Q = nodes(e) if up else un(e)
        if not Q: return
        q = Q[rng.integers(len(Q))]; e2 = canon(sub(e, q, (W[rng.integers(len(W))], sub(e, q)) if up else sub(e, q)[1])); lo, hi = (e, e2) if up else (e2, e)
        lw = log(sum(canon(sub(lo, q, (u, sub(lo, q)))) == hi for q in nodes(lo) for u in W) / len(nodes(lo)) / len(W)); lu = log(sum(canon(sub(hi, q, sub(hi, q)[1])) == lo for q in un(hi)) / len(un(hi)))
        st2 = s.state(st.top, [x if j != k else (e2, None) for j, x in enumerate(st.items())]); ch.mh(st2, log(st2.trees.count(e2) / st.trees.count(e)) + (lu - lw if up else lw - lu))

# ---------------- deep move (notes/deep_search.md): one label ~ sqrt(fast posterior ratio); the MH ratio sums the weights of every label building the state, both ways
NMAX, KMAX, DREP, NODE, SUB, UN, ONE = 14, 8, 3, 4.4, 100, list(U), ("1",)  # node cap per root, root cap, levels a label may replace, ~bits per node (weights), rows for the fast scores
def frz(e, it):  # attach the fitted free constants as floats: a frozen tree evaluates with th = None; rationals stay
    if free(e): c = float(next(it)); return (e[0], frz(e[1], it), c)
    return (e[0], *[frz(c, it) if isinstance(c, tuple) else c for c in e[1:]])
def split(e):  # frozen tree -> (canonical free tree, its constants in ev order)
    if e[0] in ("x", "1"): return e, ()
    if e[0] in ("sc", "sh"): t, th = split(e[1]); return ((e[0], t), (e[2],) + th) if isinstance(e[2], float) else ((e[0], t, e[2]), th)
    a = [split(c) for c in e[1:]]; a = sorted(a, key=lambda x: repr(x[0])) if e[0] in COMM else a; return (e[0], *[t for t, _ in a]), tuple(c for _, th in a for c in th)
def nfl(e): return sum(isinstance(c, float) for c in e[1:]) + sum(nfl(c) for c in kids(e))
def up(e, q, V, X):  # rows: value of the frozen tree e with the subtree at path q replaced by each row of V
    if not q: return V
    a = [up(c, q[1:], V, X) if i == q[0] else ev(c, X, None) for i, c in enumerate(e[1:], 1) if isinstance(c, tuple)]
    return (float(e[2]) * a[0] if e[0] == "sc" else float(e[2]) + a[0]) if e[0] in ("sc", "sh") else U[e[0]](a[0]) if e[0] in U else B[e[0]](*a)
def grow(s, v, T0):
    """Contexts around frozen subtree s (column v): u(s), u(a(s)), u(a(u'(s))), a(s) (a: +1, -1, 1 - .), c + s, u(c + s), exp / sin / cos(c s) (c on a grid), s op x_j, s + c t."""
    S = [(s, v, 0, 0)]; un = lambda C, us=UN: [((u, t), U[u](w), c, n + 1) for t, w, c, n in C for u in us]; A1 = un(S); r, md, lo = np.ptp(v) + 1e-12, np.median(np.abs(v)) + 1e-12, v.min()
    fx = [(e, w2, 0, n + a) for t, w, _, n in S + A1 for e, w2, a in ((("sh", t, Fraction(1)), w + 1, 1), (("sh", t, Fraction(-1)), w - 1, 1), (("sub", ONE, t), 1 - w, 2))]
    sh = [(("sh", s, float(c)), v + c, 1, 1) for c in [k * md for k in (.01, .03, .1, .3, 1, 3, 10)] + [-k * lo for k in (.3, .6, .9, .97) if lo > 0]]
    sc = lambda cs: [(("sc", s, float(c)), c * v, 1, 1) for c in cs]; rate = [g * k / r for g in (1, -1) for k in (.25, .5, 1, 2, 4, 8)]; freq = np.arange(.5, 8.01, .5) * np.pi / r
    bi = [(e, B[o](*((v, w) if e[1] is s else (w, v))), 0, 1 + n) for t, w, n in T0 if t[0] == "x" and t != s for o in B for e in [(o, s, t)] + [(o, t, s)] * (o not in COMM)]
    lin = [(("add", s, ("sc", t, float(c))), v + c * w, 1, 2 + n) for t, w, n in T0 if t != s for c in md / (np.median(np.abs(w)) + 1e-12) * np.array([-3, -1, -.3, -.1, .1, .3, 1, 3.])]
    C = A1 + fx[:3] + un(A1 + fx[3:]) + sh + un(sh, [u for u in UN if u not in ("exp", "neg")]) + un(sc(rate), [u for u in UN if u == "exp"]) + un(sc(freq), [u for u in UN if u in ("sin", "cos")]) + bi + lin
    return C, np.array([c[1] for c in C], float).reshape(len(C), len(v)), np.array([c[2] for c in C], int), np.array([c[3] for c in C], int)
def prep(m, t, F):  # projection onto [1, rows of F] in the working space of top t, on the <= SUB data rows used by the fast scores
    ix, sw, wm, tc, zz = m.fs[t]; Fc = (F - (F @ wm)[..., None]) * sw; Q = np.linalg.qr(Fc.T)[0] if len(F) else np.zeros((len(ix), 0)); r = tc - Q @ (Q.T @ tc); return Q, r, zz - r @ r
def dfast(m, t, pr, C, d):  # fast log evidence (top t's working response, SUB rows) of a + b . F + b' * (each row of C); C = None: a + b . F alone; pr = prep(m, t, F)
    ix, sw, wm, tc, zz = m.fs[t]; Q, r, R0 = pr; sc = m.W[t].zz / zz
    if C is None: return m.pre(t, sc * R0, d)
    Cc = (C - (C @ wm)[..., None]) * sw; Cp = Cc - (Cc @ Q) @ Q.T; n2 = (Cp ** 2).sum(1)
    return np.nan_to_num(m.pre(t, sc * (R0 + np.where(n2 > 1e-8 * (Cc ** 2).sum(1), (Cp @ r) ** 2 / n2, np.nan)), d), nan=-INF)
OPI = {o: i for i, o in enumerate([*BITS, "x", "1"])}
def table(m, st):
    """Labels (root k / -1 new, path, subtree / None = delete), fast `gain`, size `pen`: top <= DREP levels of a subtree -> context around a sub-subtree; add leaf / context / clone."""
    if "fs" not in m.__dict__:  # the data rows used by the fast scores; memo of grow()
        ix = np.linspace(0, m.N - 1, min(m.N, SUB)).astype(int); m.Xs, m.fs, m.gm, m.tb = m.X[ix], {}, {}, {}
        for t_, W in m.W.items(): sw = W.sw[ix]; wm = sw ** 2 / (sw ** 2).sum(); r = W.tc[ix] / sw; tc = (r - r @ wm) * sw; m.fs[t_] = (ix, sw, wm, tc, tc @ tc)
    if st in m.tb: return m.tb[st]
    t, K, X = st.top, len(st.trees), m.Xs; it = st.items(); fz = [frz(e, iter(th)) for e, th in it]; nt = [len(th) for _, th in it]; n0 = sum(nt); F = np.array([ev(e, X, None) for e in fz]).reshape(K, len(X))
    T0 = [(("x", j), X[:, j], 1) for j in range(m.p)]; T0 += [((u, a), U[u](w), 2) for u in UN for a, w, _ in T0]; pr = {k: prep(m, t, np.delete(F, k, 0)) for k in range(K)} | {-1: prep(m, t, F)}
    blocks, lev, nn, ks, pen, nc, op = [], [], [], [], [], [], []; M = m.max_gb * 2 ** 30; nC = 9 * len(T0) + 500; E = 8 * len(X) * nC  # contexts per grow(), bytes of its array
    by = 250 * nC * (m.p + sum(len([r for r in nodes(sub(e, q)) if len(r) <= DREP]) for e in fz for q in nodes(e))); sum(T.by for T in m.tb.values()) + by > M / 2 and m.tb.clear()  # by: bytes of this table, planned before any allocation; the table cache is bounded in bytes
    if by + 4 * E > M / 16: return None  # too large for the memory limit: no deep proposal at this state
    def add(k, q, G_, c0, n_old, n_new, extra=()):  # G_ = grow(...): contexts placed at path q of root k (k = -1: a new root); c0: constants of the rest of the root; extra: one more (subtree, column)
        C, V, cn, nd = G_
        if extra: C, V, cn, nd = C + [extra], np.r_[V, extra[1][None]], np.r_[cn, 0], np.r_[nd, 0]
        V = up(fz[k], q, V, X) if k >= 0 else V; ok = np.isfinite(V).all(1) & (np.abs(V).max(1, initial=0) < 1e12); ix = np.flatnonzero(ok); n = n_new + nd[ix]; c = c0 + cn[ix]
        blocks.append((k, q, [c[0] for c in C], ix)); nn.append(n); ks.append(np.full(len(ix), k)); nc.append(c); op.append([OPI[C[i][0][0]] for i in ix] if not q else np.full(len(ix), OPI[fz[k][0]])); pen.append(LN2 * NODE * (n - n_old))
        lev.append(np.where((n <= NMAX) & (k >= 0 or K < KMAX), dfast(m, t, pr[k], V[ix], K + (k < 0) + n0 - (nt[k] if k >= 0 else 0) + c), -INF))
    def gr(s):
        if s not in m.gm: len(m.gm) > min(300, M / 8 / E) and m.gm.clear(); m.gm[s] = grow(s, ev(s, X, None), T0)  # memo bounded in bytes
        return m.gm[s]
    for k, e in enumerate(fz):
        for q in nodes(e):
            s = sub(e, q)
            for r in [r for r in nodes(s) if len(r) <= DREP]:
                s2 = sub(s, r); add(k, q, gr(s2), nt[k] - nfl(s) + nfl(s2), len(nodes(e)), len(nodes(e)) - len(nodes(s)) + len(nodes(s2)), (s2, ev(s2, X, None)) if r else ())
        if nt[k] and (V := variants(st.trees[k], X)):
            add(-1, (), ([(frz(st.trees[k], iter(th)),) for _, th in V], np.array([v for v, _ in V]), np.full(len(V), nt[k]), np.full(len(V), len(nodes(e)) - 1)), 0, 0, 1)
        blocks.append((k, (), [None], [0])); nn.append([0]); ks.append([k]); nc.append([0]); op.append([-1]); lev.append([dfast(m, t, pr[k], None, K - 1 + n0 - nt[k])]); pen.append([-LN2 * NODE * len(nodes(e))])
    for a, w, _ in T0[:m.p]: add(-1, (), gr(a), 0, 0, 1, (a, w))
    cat = np.concatenate; m.tb[st] = NS(by=by, gain=cat(lev) - dfast(m, t, pr[-1], None, K + n0), pen=cat(pen), blocks=blocks, off=np.cumsum([0] + [len(b[3]) for b in blocks]), nn=cat(nn), k=cat(ks), nc=cat(nc), op=cat(op), it=it, fz=fz); return m.tb[st]
def lw(T, beta): return (beta * T.gain - T.pen) / 2  # locally balanced: sqrt of the (fast, tempered) posterior ratio
def build(T, i):  # items of the state that label i of table T proposes
    b = int(np.searchsorted(T.off, i, "right")) - 1; k, q, C, ix = T.blocks[b]; c = C[ix[i - T.off[b]]]
    if not c: return [x for j, x in enumerate(T.it) if j != k]
    e, th = split(sub(T.fz[k], q, c) if k >= 0 else c); n = norm(e); e = n if n[0] == e[0] and len(nodes(n)) == len(nodes(e)) else e  # factors of a monomial in canonical order (same size and top node: qto's filter holds)
    return [x for j, x in enumerate(T.it) if j != k] + [(e, th)]
def qto(st, T, tgt, beta):  # log prob that the deep proposal at st gives tgt: sum over every label that builds it (found by root, size, constants, top node; then built)
    a, b = Counter(st.trees), Counter(tgt.trees); rem, new = list((a - b).elements()), list((b - a).elements()); w = lw(T, beta)
    if len(rem) > 1 or len(new) > 1 or not rem + new or st.top != tgt.top: return -INF
    ok = np.isin(T.k, [k for k, e in enumerate(st.trees) if e in rem] or [-1]) & np.isfinite(w) & ((T.nn == len(nodes(new[0]))) & (T.nc == nth(new[0])) & (T.op == OPI[new[0][0]]) if new else T.nn == 0)
    idx = [i for i in np.flatnonzero(ok) if sorted(e for e, _ in build(T, i)) == sorted(tgt.trees)]; return logsumexp(w[idx]) - logsumexp(w) if idx else -INF
def deep(s, ch):  # the reverse table is only built when the forward part of the MH ratio could accept (log q(y -> x) <= 0)
    x, b = ch.st, ch.beta; T = table(s, x); y = T and s.state(x.top, build(T, sample(ch.rng, lw(T, b)))); lu = log(ch.rng.random())
    if not T or y.lev == -INF or y is x: return
    a = b * (y.lev - x.lev) + y.lpr - x.lpr - qto(x, T, y, b)
    if lu < a and (Ty := table(s, y)) and lu < a + qto(y, Ty, x, b): ch.st = y; ch.acc[ch.mv] = ch.acc.get(ch.mv, 0) + 1
Model.deep = deep
class Chain:
    def __init__(s, st, beta, seed): s.st, s.beta, s.rng, s.acc, s.mv = st, beta, np.random.default_rng(seed), {}, None
    def mh(s, st2, lq):
        ok = np.log(s.rng.random()) < s.beta * (st2.lev - s.st.lev) + st2.lpr - s.st.lpr + lq; s.acc[s.mv] = s.acc.get(s.mv, 0) + (ok and st2 is not s.st)
        if ok: s.st = st2
def xvars(e): return {e[1]} if e[0] == "x" else set().union(*[xvars(c) for c in kids(e)]) if kids(e) else set()

def run(X, y, noise="normal", chains=4, betas=(1., .4), sweeps=40, steps=None, seed=0, mv=MOVES, init=None, stop=None, warm=None, m=None, t_end=INF, max_gb=8, **kw):
    """-> model (cache: every scored state), cold traces. Even chains start at the screen's best state, odd ones empty. p > 12: stage 1 leaves only, stage 2 the shallow
    library over the chains' variables. stop = M: a stage ends once all chains' modal states of the last M sweeps agree and none improved (truncates the chain, not the prior)."""
    keep, m = m is not None and X.shape[1] <= 12, m or Model(X, y, noise); m.t_end, m.max_gb = t_end, max_gb; steps = steps or (5 if X.shape[1] <= 4 else 10); tr, L, big = [[] for _ in range(chains)], None, X.shape[1] > 12; hb = [-INF]
    for stage in range(1 + big):
        cold = [l[0].st for l in L] if L else []; K = [len(c.trees) for c in cold]
        if not keep: m.build(**(kw if not big else dict(level=-1) if stage == 0 else dict(kw, vs=sorted(set().union(*[xvars(e) for c in cold for e in c.trees])), res=[m.now(c) for c in cold if c.top == 0])))
        if big and stage == 0: names, pm = ["informed"], np.ones(1)
        else: names, pm = list(mv), np.array(list(mv.values())) / sum(mv.values())
        path = m.greedy(min(len(y) // 4, 80)) if big else None  # p > 12: even chains start at the best prefix of a greedy path, odd ones at its (overfitted) end; stage 2: a new path on the larger pool
        start = [init or ((max(path, key=lambda st: st.lp), m.state(0, []) if stop else path[-1]) if path else (m.best, m.state(0, [])))[c % 2] for c in range(chains)]
        w = warm and not L and m.state(warm.top, warm.items()); start = [max(st, w, key=lambda s: s.lp) if w and c % 2 == 0 else st for c, st in enumerate(start)]  # warm: even chains start at the better of their start and this state
        L = L or [[Chain(start[c], b, (seed, c, i)) for i, b in enumerate(betas)] for c in range(chains)]
        for l in L[::2] if big and stage else (): l[0].st = max([l[0].st, *path], key=lambda st: st.lp)  # an even chain moves to that path's best state if it is better (initialisation)
        for l in L:
            l[0].st = m.climb(l[0].st) if l[0].st.lev > -INF and l[0].st.top in m.W else l[0].st  # starts moved to a local optimum
        for it in range(sweeps):
            for c, l in enumerate(L):
                for ch in l:
                    for _ in range(steps): ch.mv = names[ch.rng.choice(len(names), p=pm)]; time.time() < t_end and getattr(m, ch.mv)(ch)
                for i in range(len(l) - 1):
                    if np.log(l[0].rng.random()) < (l[i].beta - l[i + 1].beta) * (l[i + 1].st.lev - l[i].st.lev): l[i].st, l[i + 1].st = l[i + 1].st, l[i].st
                tr[c].append(l[0].st)
            hb.append(max([hb[-1]] + [t[-1].lp for t in tr]))
            if time.time() > t_end or stop and it + 1 >= stop and hb[-1] == hb[-stop] and len({max(t[-stop:], key=t[-stop:].count) for t in tr}) == 1: break  # t_end: wall-clock stop (truncates the chain)
    m.acc = {k: sum(l[0].acc.get(k, 0) for l in L) for k in mv}; m.sweeps = len(tr[0]); return m, tr

LIN, M_STOP, T_BF = -.5, 10, 3.  # shallow grammar level; stop after M sweeps of agreement; expand when a deeper state beats the shallow MAP by T nats (BF ~ 20), fixed once
def shallow(e): return e[0] == "x" or e[0] in ("mul", "sq", "cube", "div", "inv") and all(map(shallow, kids(e)))  # products of powers
def fast(X, y, noise="normal", chains=4, seed=0, budget=INF, max_gb=8, **kw):
    """(1) shallow chains (products of powers), early stop; (2) exact check: shallow MAP + each of the 30 best deeper pool roots, its top flip, product roots grown by x_j;
    (3) a state better by T_BF nats -> full run on the same model (early stop, even chains warm-started there). budget: wall-clock seconds, checked once per sweep. -> model, traces"""
    t_end = time.time() + budget; m, tr = run(X, y, noise, chains, betas=(1.,), seed=seed, mv=dict(informed=1.), stop=M_STOP, level=LIN, t_end=t_end, max_gb=max_gb); b = max(m.cache.values(), key=lambda s: s.lp)
    vs = sorted(set().union(set(range(X.shape[1])) if X.shape[1] <= 12 else set(), *[xvars(e) for t in tr for e in t[-1].trees])); K = len(b.trees)
    m.build(vs=vs, res=[m.now(b)] if b.top == 0 else (), lite=X.shape[1] > 12)  # p <= 12: the full v2 pool, kept by the expanded run
    for a in dict.fromkeys([b, m.state(b.top, [(e, th) for e, th in b.items() if e[0] == "x"])] + [m.state(0, [(("x", j), ()) for j in vs])] * (4 * len(vs) <= min(m.N, 200))) if b.top in m.W else ():  # next to the shallow MAP, its linear part, and a linear term in every input (a polynomial or the exp top can stand in for a deeper term)
        if a.lev == -INF: continue
        R, _, _, _, c, d, _ = m.proj(a.top, a); g = np.nan_to_num(m.pre(a.top, R + c * c / d, len(a.trees) + 1 + m.nE) + m.pri(a.trees)[1][m.tid], nan=-INF); g[[a is not b and shallow(m.pt[j]) or m.pt[j] in b.trees for j in m.tid]] = -INF
        x = max([m.state(a.top, a.items() + [(m.pt[m.tid[i]], m.pth[i])]) for i in np.argsort(-g)[:30] if np.isfinite(g[i])] or [a], key=lambda s: s.lp); a is not b and x.lev > -INF and m.climb(x)
    if 1 - b.top in m.tops: m.state(1 - b.top, b.items())
    for k, e in [(k, e) for k, e in enumerate(b.items()) if e[0][0] == "mul"]: [m.state(b.top, it + [(norm(("mul", e[0], ("x", j))), ())]) for j in vs for it in (b.items(), b.items()[:k] + b.items()[k + 1:])]  # a product root grows by one factor
    lp = lambda S: logsumexp([s.lp for s in S]) if S else -INF; sh = [s for s in m.cache.values() if all(map(shallow, s.trees)) and np.isfinite(s.lp)]; dp = [s for s in m.cache.values() if s not in sh and np.isfinite(s.lp)]
    m.deep_mass, m.expanded, m.sweeps_shallow, m.sweeps = float(np.exp(lp(dp) - np.logaddexp(lp(sh), lp(dp)))), max(s.lp for s in m.cache.values()) > b.lp + T_BF, m.sweeps, 0
    if not m.expanded: return m, tr
    return run(X, y, noise, chains, seed=seed, stop=M_STOP, warm=max(m.cache.values(), key=lambda s: s.lp), m=m, t_end=t_end, max_gb=max_gb, **kw)  # same model: its cache (every scored state) and library are kept
