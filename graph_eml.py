"""ONE model (v2): posterior over EML graphs  p(G | y, noise) ∝ 2^-bits(G) p(y | G, noise).
  G = (top, S):  mu = a + sum_{k in S} b_k root_k   (top = 0)   or   mu = eml(a + sum b_k root_k, 1) = exp(.)   (top = 1: one more EML node, 2 bits)
  root = tree over x_j with node types U, B (proven EML subgraphs, chosen BITS), sc = c*., sh = c + .  (c: free real, or a rational at rat_bits)
  S is a SET of canonical trees (commutative arguments sorted); a subgraph used twice costs a pointer (DAG price).
  Prior: log2 p(G) = log2 K! - (K + 1) - bits(S) - 2 top   (K ~ Geometric(1/2), roots i.i.d. 2^-bits as a set = the BB(1, M) inclusion prior
  over a base measure 2^-bits as M -> inf; on K leaves out of p it is BB(1, p) up to O(K^2 / p)).
  Noise is SET per run: normal N(mu, sigma) | lognormal LogN(ln mu, sigma) | poisson Poisson(mu).
  Evidence: a, b, sigma collapsed under Zellner's g-prior (g = N) in closed form when the mean is linear (normal + top 0, lognormal + top 1);
  otherwise Gauss-Newton (LM) from a working-LS start + Laplace with the same unit-information charge: 1/2 log N per b_k and per free constant.
Inference (all MH on the exact target above; fast closed-form scores only build proposals):
  informed add / delete / swap of a root over a screened pool of shallow trees (rank-1 updates, Barker weights), block moves (1 or 2 roots <-> a pair),
  a state-level independence proposal (top, 1-2 roots) from the screen, a root independence proposal lib + prior mixture, subtree regrow from the
  prior, exp / unary wrap of a root or of the output, parallel tempering, several chains. notes/graph_v2.md."""
import numpy as np
from math import log, lgamma, comb
from fractions import Fraction
from scipy.optimize import least_squares
from scipy.special import xlogy, gammaln, logsumexp
np.seterr(all="ignore"); LN2, INF = log(2), np.inf
BITS = dict(eml=1, add=2, mul=2, sub=2.5, div=2.5, sq=2.5, inv=3, sqrt=3, cube=4, exp=2, ln=2, sin=3.5, cos=3.5, neg=4, sc=2, sh=2)
U = dict(sq=lambda a: a * a, cube=lambda a: a ** 3, sqrt=np.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=np.exp, ln=np.log, sin=np.sin, cos=np.cos)
B = dict(add=np.add, sub=np.subtract, mul=np.multiply, div=np.divide, eml=lambda a, b: np.exp(a) - np.log(b))
COMM, RANK, EPS = ("add", "mul"), 1e-5, .2
rat_bits = lambda r: 1 + 2 * np.log2(abs(Fraction(r).numerator) + 1) + 2 * np.log2(Fraction(r).denominator)
kids = lambda e: [c for c in e[1:] if isinstance(c, tuple)]
free = lambda e: e[0] in ("sc", "sh") and len(e) == 2

def nth(e): return free(e) + sum(nth(c) for c in kids(e))
def canon(e): return e if e[0] in ("x", "1") else (e[0], *(sorted(a, key=repr) if e[0] in COMM else a)) if (a := [canon(c) if isinstance(c, tuple) else c for c in e[1:]]) else e
def bits(trees, p):  # description length of the DAG: a constant-free subgraph seen before costs a pointer
    seen = set()
    def b(e):
        if e[0] in ("x", "1"): return 1 + np.log2(p) if e[0] == "x" else 2.
        if e in seen: return 1 + np.log2(len(seen))
        if not nth(e): seen.add(e)
        return BITS[e[0]] + (rat_bits(e[2]) if len(e) > 2 and e[0] in ("sc", "sh") else 0) + sum(b(c) for c in kids(e))
    return sum(b(e) for e in trees)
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

def variants(e, X, ctx=None, cap=16):
    """[(values, theta)]: every free constant of e on a small grid chosen by its context (frequency under sin / cos, rate under exp, shift keeping the argument positive)."""
    o = e[0]
    if o in ("x", "1"): return [(ev(e, X, None), ())]
    if o in B: out = [(B[o](a, b), ta + tb) for a, ta in variants(e[1], X, o, cap) for b, tb in variants(e[2], X, o, cap)]
    elif not free(e): out = [(U[o](v) if o in U else float(e[2]) * v if o == "sc" else float(e[2]) + v, th) for v, th in variants(e[1], X, o, cap)]
    else:
        out = []
        for v, th in variants(e[1], X, ctx, cap):
            r, m = np.ptp(v) + 1e-12, np.median(np.abs(v)) + 1e-12
            cs = [k * m for k in (.01, .03, .1, .2, .3, .5, 1, 2, 3, 10)] + [-k * v.min() for k in (.3, .6, .9, .97) if v.min() > 0] if o == "sh" else \
                np.arange(.25, 8.01, .25) * np.pi / r if ctx in ("sin", "cos") else [s * k / r for s in (1, -1) for k in (.25, .5, 1, 2, 4, 8)] if ctx == "exp" else [s * k for s in (1, -1) for k in (.1, .3, 1, 3)]
            out += [(c * v, (c, *th)) if o == "sc" else (c + v, (c, *th)) for c in cs if o == "sc" or (v + c > 0).all()]
    out = [(v, th) for v, th in out if np.isfinite(v).all() and np.abs(v).max() < 1e12]
    return out if len(out) <= cap else [out[i] for i in sorted(np.random.default_rng(len(out)).choice(len(out), cap, replace=False))]

def grammar(vs, level):
    """Shallow trees from the graph's own node types over variables vs. level 0: unary + products; 1: depth 1; 2: depth 2; levels 1, 2 add ln(.) and ln(. + c) on top."""
    L0 = [("x", j) for j in vs]; C0 = [("sc", a) for a in L0]; A = ("add", "sub", "mul", "div")
    pair = lambda b, P, Q: [(b, a, c) for a in P for c in Q if (repr(a) < repr(c) if b in COMM else a != c)]
    L1u = [(u, a) for u in U for a in L0] + [(u, c) for u in ("sin", "cos", "exp") for c in C0]
    if level == 0: return L0 + L1u + pair("mul", L0, L0)
    L1 = L1u + [e for b in A for e in pair(b, L0, L0)] + [("add", a, c) for a in L0 for c in C0 if a != c[1]]; G = L0 + L1
    if level == 2:
        G = G + [(u, a) for u in U for a in L1 if not (u in ("exp", "ln") and a[0] in ("exp", "ln"))] + [e for b in A for e in pair(b, L1u, L1u)] \
            + [(b, a, f) for b in A for a in L0 + C0 for f in L1 if not (a[0] == "sc" and b in ("mul", "div"))] + [("div", f, a) for a in L0 for f in L1]
    G = G + [("ln", g) for g in G if g[0] != "exp"] + [("ln", ("sh", g)) for g in G]
    return [e for e in dict.fromkeys(map(canon, G)) if nth(e) <= 2]

def library(X, vs, level, cap):
    """Every grammar tree x constant grid, finite on the data, deduped up to a + b * column on data + 16 extra points (cheapest kept). -> [(tree, theta, column, bits)]"""
    N, p = X.shape; P = np.r_[X, np.random.default_rng(0).uniform(X.min(0), X.max(0), (16, p))]; keep = {}; fp = np.r_[:min(N, 32), N:N + 16]
    for b, e in sorted(((bits([e], p), e) for e in grammar(vs, level)), key=lambda t: t[0]):
        for v, th in variants(e, P, cap=cap):
            f = v[fp] - v[fp].mean(); m = f[np.argmax(np.abs(f))]
            if abs(m) > 1e-9 * (1 + np.abs(v).max()): keep.setdefault(np.round(f / m, 7).tobytes(), (e, th, v[:N], b))
    return list(keep.values())

class State:
    def __init__(s, top, trees, lev, lpr, v): s.top, s.trees, s.lev, s.lpr, s.v, s.lp = top, trees, lev, lpr, v, lev + lpr
    def items(s):  # [(tree, its fitted constants)]
        i = np.cumsum([1 + len(s.trees)] + [nth(e) for e in s.trees]); return [(e, tuple(s.v[i[k]:i[k + 1]])) for k, e in enumerate(s.trees)]

class Model:
    def __init__(s, X, y, noise="normal"):
        s.X, s.y, s.noise, s.cache, s.th0 = X, np.asarray(y, float), noise, {}, {}; s.N, s.p = N, p = X.shape
        assert noise in ("normal", "lognormal", "poisson") and (noise == "normal" or y.min() >= (noise == "lognormal") * 1e-300)
        s.z = np.log(s.y) if noise == "lognormal" else s.y; zc = s.z - s.z.mean(); s.zz = zc @ zc; s.big = 1e3 * np.sqrt(s.zz)
        s.c0 = np.sum(xlogy(s.y, s.y) - s.y - gammaln(s.y + 1)) if noise == "poisson" else \
            lgamma((N - 1) / 2) - (N - 1) / 2 * np.log(np.pi * s.zz) - np.log(N) / 2 - (np.log(s.y).sum() if noise == "lognormal" else 0)
    # ---------------- exact target: log evidence of a structure (closed form or LM + Laplace), log prior, cache
    def work(s, top):  # weights and working response in which the mean is (nearly) linear: fast scores and LM starts
        y = s.y; m = np.maximum(y, 1e-6 * np.abs(y).max()) if s.noise == "normal" else y + .5 * (s.noise == "poisson")
        w, t = {("normal", 0): (1 + 0 * y, y), ("normal", 1): (m * m, np.log(m)), ("lognormal", 0): (y ** -2., y), ("lognormal", 1): (1 + 0 * y, s.z),
                ("poisson", 0): (1 / m, y), ("poisson", 1): (m, np.log(m))}[s.noise, top]; return w, t
    def res(s, top, eta):
        mu = np.exp(np.minimum(eta, 700)) if top else eta
        r = s.y - mu if s.noise == "normal" else s.z - (eta if top else np.log(mu)) if s.noise == "lognormal" else np.sign(s.y - mu) * np.sqrt(2 * (xlogy(s.y, s.y / mu) - s.y + mu))
        return np.where(np.isfinite(r), r, s.big)
    def lev(s, rss, d):  # d = number of collapsed reals besides the intercept (b's + free constants)
        if s.noise == "poisson": return s.c0 - rss / 2 - (d + 1) / 2 * np.log(s.N)
        return s.c0 + (s.N - 1 - d) / 2 * np.log1p(s.N) - (s.N - 1) / 2 * np.log1p(s.N * rss / s.zz)
    def design(s, trees, th, X=None): it = iter(th); X = s.X if X is None else X; return np.c_[np.ones(len(X)), *[ev(e, X, it) for e in trees]]
    def fit(s, top, trees, th0, tol=1e-9):  # -> log evidence, v = (a, b, theta), Jacobian
        K = len(trees); D0 = s.design(trees, th0); f = lambda v: s.res(top, s.design(trees, v[1 + K:]) @ v[:1 + K])
        if not (np.isfinite(D0).all() and np.abs(D0).max() < 1e12): return -INF, None, None
        w, t = s.work(top); sw = np.sqrt(w); v = np.r_[np.linalg.lstsq(D0 * sw[:, None], t * sw, rcond=None)[0], th0]; J = D0
        if len(th0) or (s.noise, top) not in (("normal", 0), ("lognormal", 1)):
            r = least_squares(f, v, method="lm", xtol=tol, ftol=tol, gtol=tol, max_nfev=(40 if tol > 1e-12 else 400) * (len(v) + 1)); v, J = r.x, r.jac
        rr = f(v); nJ = np.linalg.norm(J, axis=0)
        if not (np.isfinite(J).all() and (nJ > 0).all() and (np.abs(rr) < s.big).all()): return -INF, v, J
        sv = np.linalg.svd(J / nJ, compute_uv=False); return (s.lev(rr @ rr, K + len(th0)) if sv[-1] > RANK * sv[0] else -INF), v, J
    def lprior(s, top, trees):  # trees: sorted tuple (a multiset: a tree with free constants may repeat)
        K = len(trees); return lgamma(K + 1) - sum(lgamma(trees.count(e) + 1) for e in set(trees)) - LN2 * (K + 1 + BITS["exp"] * top + bits(trees, s.p))
    def init(s, e):  # default constants of a tree: the grid variant most correlated with the response
        if e not in s.th0:
            V = variants(e, s.X) if nth(e) else [(None, ())]; c = [abs(np.corrcoef(v, s.z)[0, 1]) if np.ptp(v) > 0 else 0 for v, _ in V] if nth(e) else [0]
            s.th0[e] = V[int(np.argmax(c))][1] if V else None
        return s.th0[e]
    def state(s, top, items):
        """Cached exact log posterior of a structure. items: [(tree, constants or None)] in any order (canonical sorted multiset made here)."""
        items = sorted(items, key=lambda t: repr(t[0])); trees = tuple(e for e, _ in items); k = (top, trees)
        if k not in s.cache:
            th0 = [s.init(e) if th is None else th for e, th in items]
            lev, v, _ = s.fit(top, trees, np.array([t for th in th0 for t in th], float)) if all(th is not None for th in th0) else (-INF, None, None)
            s.cache[k] = State(top, trees, lev, s.lprior(top, trees), v)
        return s.cache[k]
