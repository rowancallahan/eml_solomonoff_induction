"""ONE model (v2): posterior over EML graphs  p(G | y, noise) ∝ 2^-bits(G) p(y | G, noise).
  G = (top, S):  mu = a + sum_{k in S} b_k root_k   (top = 0)   or   mu = eml(a + sum b_k root_k, 1) = exp(.)   (top = 1: one more EML node, 2 bits)
  root = tree over x_j with node types U, B (proven EML subgraphs, chosen BITS), sc = c*., sh = c + .  (c: free real, or a rational at rat_bits)
  S is a SET of canonical trees (commutative arguments sorted); a subgraph used twice costs a pointer (DAG price).
  Prior: log2 p(G) = log2 K! - (K + 1) - bits(S) - 2 top   (K ~ Geometric(1/2), roots i.i.d. 2^-bits as a set = the BB(1, M) inclusion prior
  over a base measure 2^-bits as M -> inf; on K leaves out of p it is BB(1, p) up to O(K^2 / p)).
  Noise is SET per run: normal N(mu, sigma) | lognormal LogN(ln mu, sigma) | poisson Poisson(mu).
  Evidence: a, b, sigma collapsed under Zellner's g-prior (g = N) in closed form when the mean is linear (normal + top 0, lognormal + top 1);
  otherwise Gauss-Newton (LM) from a working-LS start + Laplace with the same unit-information charge: 1/2 log N per b_k and per free constant.
Model(X, y, noise).score(top, trees).lp = log p(y | G, noise) + log p(G).  The search over graphs is infer.py."""
import numpy as np; from math import log, lgamma; from fractions import Fraction
from scipy.optimize import least_squares; from scipy.special import xlogy, gammaln, logsumexp
np.seterr(all="ignore"); LN2, INF = log(2), np.inf
BITS = dict(eml=1, add=2, mul=2, sub=2.5, div=2.5, sq=2.5, inv=3, sqrt=3, cube=4, exp=2, ln=2, sin=3.5, cos=3.5, neg=4, sc=2, sh=2)
U = dict(sq=lambda a: a * a, cube=lambda a: a ** 3, sqrt=np.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=np.exp, ln=np.log, sin=np.sin, cos=np.cos)
B = dict(add=np.add, sub=np.subtract, mul=np.multiply, div=np.divide, eml=lambda a, b: np.exp(a) - np.log(b))
COMM, RANK, RHO = ("add", "mul"), 1e-5, (.1, .3, 1., 3., 10., 30.)
ZOP = sum(2. ** -b for b in BITS.values()); LZ = np.log2(1.25 + ZOP); CF, CR, NST = np.log2(4 / 3), 2 + np.log2(1.061), 4
# Kraft: per node, leaves x_j 1/2 + '1' 1/4 + pointers <= 1/2 + ops ZOP, all / 2^LZ; a constant is free (3/4, CF bits) or rational (1/4, CR + rat_bits; sum_r 2^-rat_bits <= 1.061); NST starts per fit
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
def ev(e, X, th):  # th: iterator over the free constants, depth first, a node's own constant before its child's
    o = e[0]
    if o in ("x", "1"): return X[:, e[1]] if o == "x" else np.ones(len(X))
    if o in ("sc", "sh"): c = float(e[2]) if len(e) > 2 else next(th); v = ev(e[1], X, th); return c * v if o == "sc" else c + v
    if o in U: return U[o](ev(e[1], X, th))
    a = ev(e[1], X, th); return B[o](a, ev(e[2], X, th))
def box(e, lo, hi, th):  # interval of a tree over the box [lo, hi] of the inputs, None if it is not finite somewhere on it (ln / sqrt of <= 0, a zero in a denominator, exp overflow); conservative: x - x is not 0
    if e[0] in ("x", "1"): return (lo[e[1]], hi[e[1]]) if e[0] == "x" else (1., 1.)
    o = e[0]; k = (next(th) if free(e) else float(e[2])) if o in ("sc", "sh") else 0; A = [box(c, lo, hi, th) for c in kids(e)]; pr = lambda a, b, c, d: (min(a * c, a * d, b * c, b * d), max(a * c, a * d, b * c, b * d))
    if None in A: return None
    (a, b), (c, d) = A[0], A[-1]; sn = lambda a, b: (-1. if np.ceil((a + np.pi / 2) / (2 * np.pi)) <= np.floor((b + np.pi / 2) / (2 * np.pi)) else min(np.sin(a), np.sin(b)), 1. if np.ceil((a - np.pi / 2) / (2 * np.pi)) <= np.floor((b - np.pi / 2) / (2 * np.pi)) else max(np.sin(a), np.sin(b)))
    if o == "ln" and a <= 0 or o == "sqrt" and a < 0 or o == "inv" and a <= 0 <= b or o in ("div", "eml") and (c <= 0 <= d if o == "div" else c <= 0) or o in ("exp", "eml") and b > 700 or not np.isfinite([a, b, c, d]).all(): return None
    return dict(sq=lambda: (0. if a <= 0 <= b else min(a * a, b * b), max(a * a, b * b)), cube=lambda: (a ** 3, b ** 3), sqrt=lambda: (a ** .5, b ** .5), inv=lambda: (1 / b, 1 / a), neg=lambda: (-b, -a), exp=lambda: (np.exp(a), np.exp(b)), ln=lambda: (np.log(a), np.log(b)),
                sin=lambda: sn(a, b), cos=lambda: sn(a + np.pi / 2, b + np.pi / 2), sc=lambda: (min(k * a, k * b), max(k * a, k * b)), sh=lambda: (k + a, k + b), add=lambda: (a + c, b + d), sub=lambda: (a - d, b - c), mul=lambda: pr(a, b, c, d), div=lambda: pr(a, b, 1 / d, 1 / c),
                eml=lambda: (np.exp(a) - np.log(d), np.exp(b) - np.log(c)))[o]()
def finite(e, lo, hi, th, cap=2000):  # is the tree proven finite on the whole box? Where the interval test fails (it takes two copies of an input as independent), halve the box along one used input and test both halves;
    u = sorted({sub(e, q)[1] for q in nodes(e) if sub(e, q)[0] == "x"}); todo, n = [(np.array(lo, float), np.array(hi, float), 0)], 0  # true only if every cell passes; a pole always sits in a failing cell (they are closed), so it runs into the depth limit or the cap
    while todo:
        l, h, d = todo.pop(); n += 1
        if box(e, l, h, iter(th)) is not None: continue
        if not u or d >= 12 * len(u) or n + len(todo) + 2 > cap: return False
        j = max(u, key=lambda j: (h[j] - l[j]) / (hi[j] - lo[j] + 1e-300)); a, b = h.copy(), l.copy(); a[j] = b[j] = (l[j] + h[j]) / 2; todo += [(l, a, d + 1), (b, h, d + 1)]
    return True
def show(e, th=None):
    if e[0] in ("x", "1"): return f"x{e[1] + 1}" if e[0] == "x" else "1"
    if e[0] in ("sc", "sh"): c = str(e[2]) if len(e) > 2 else "c" if th is None else f"{next(th):.4g}"; return f"{c}{'*' if e[0] == 'sc' else ' + '}{show(e[1], th)}" if e[0] == "sc" else f"({c} + {show(e[1], th)})"
    return f"{e[0]}({', '.join(show(c, th) for c in e[1:])})"
def nodes(e, path=()): return [path] + [q for i, c in enumerate(e[1:], 1) if isinstance(c, tuple) for q in nodes(c, path + (i,))]
def sub(e, path, new=None): return (e if new is None else new) if not path else sub(e[path[0]], path[1:]) if new is None else (*e[:path[0]], sub(e[path[0]], path[1:], new), *e[path[0] + 1:])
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
class State:
    def __init__(s, top, trees, lev, lpr, v): s.top, s.trees, s.lev, s.lpr, s.v, s.lp = top, trees, lev, lpr, v, lev + lpr
    def items(s):  # [(tree, its fitted constants)]
        i = np.cumsum([1 + len(s.trees)] + [nth(e) for e in s.trees]); return [(e, tuple(s.v[i[k]:i[k + 1]])) for k, e in enumerate(s.trees)]
class Model:
    def __init__(s, X, y, noise="normal"):
        s.X, s.y, s.noise, s.th0 = X, np.asarray(y, float), noise, {}; s.N, s.p = N, p = X.shape
        assert noise in ("normal", "lognormal", "poisson") and (noise == "normal" or y.min() >= (noise == "lognormal") * 1e-300)
        s.z = np.log(s.y) if noise == "lognormal" else s.y; zc = s.z - s.z.mean(); s.zz = zc @ zc; s.big = 1e3 * np.sqrt(s.zz)
        s.c0 = np.sum(xlogy(s.y, s.y) - s.y - gammaln(s.y + 1)) if noise == "poisson" else \
            lgamma((N - 1) / 2) - (N - 1) / 2 * np.log(np.pi * s.zz) - np.log(N) / 2 - (np.log(s.y).sum() if noise == "lognormal" else 0)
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
    def dense(s):
        """Every input at once (normal noise): y = a + Z b + e, b ~ N(0, lam s2 I) on the standardised inputs; a, b, s2 integrated out, lam averaged over a grid of signal / noise ratios, at most 1 (unit information, as g = N: without that limit a linear equation in few inputs would score up to 1,000 nats more here than as a graph). The size prior's mass of k = p, 1 / (p + 1)^2.
        -> a State with every input as a root and the posterior mean coefficients"""
        mu, sd = s.X.mean(0), s.X.std(0); sd = np.where(sd > 0, sd, 1.); Z, t = (s.X - mu) / sd, s.y - s.y.mean(); d, Q = np.linalg.eigh(Z @ Z.T); d = np.maximum(d, 0); lam = np.minimum(np.array(RHO) * (s.N - 1) / d.sum(), 1.); w = 1 / (1 + lam[:, None] * d); q = Q.T @ t
        l = np.log(w).sum(1) / 2 - (s.N - 1) / 2 * np.log((w * q * q).sum(1) / s.zz); u = np.exp(l - logsumexp(l)) * lam; b = Z.T @ (Q @ (u @ w * q)) / sd
        return State(0, tuple(("x", j) for j in range(s.p)), s.c0 + logsumexp(l) - log(len(lam)), -LN2 * (1 + np.log2(1.25)) - 2 * log(s.p + 1) - np.log1p(2 ** -(1 + LZ)), np.r_[s.y.mean() - mu @ b, b])
    def pk(s, top, n, l):  # log prior of an equation = a linear part with l plain inputs + n non-linear roots, up to the roots' code. n = 0: every input (1 / (p + 1)^2, top 0 only; dense) or a size l ~ 1 / ((l + 1)(l + 2)).
        # n > 0: a linear part is one more root, l ~ 2 / (l (l + 1)), so that one plain term costs what a leaf root costs in the code. Then which l inputs, uniformly.
        n, l = np.asarray(n), np.asarray(l); L = np.clip(l, 0, s.p); C = gammaln(s.p + 1) - gammaln(L + 1.) - gammaln(s.p - L + 1.); one = (n > 0) & (L > 0); K = n + one
        a = np.where(n == 0, log((s.p + 2) / (s.p + 1)) - np.log((L + 1.) * (L + 2.)) - C + (0 if top else np.log1p(-(s.p + 1.) ** -2)), np.where(one, -LN2 * (1 + LZ) + np.log(2 / np.maximum(L * (L + 1.), 1)) - C, 0.))
        return np.where((l <= s.p) & (n >= 0) & (l >= 0), a + gammaln(K + 1.) - LN2 * (K + 1 + 2 * top + np.log2(1.25)) - np.log1p(2 ** -(1 + LZ)), -INF)  # last term: the sum over all equations is at most 1 + 2^-(1 + LZ)
    def lprior(s, top, trees):  # trees: sorted tuple (a multiset: a tree with free constants may repeat); top: 4/5 and 1/5
        O = [e for e in trees if e[0] != "x"]; return float(s.pk(top, len(O), len(trees) - len(O))) - sum(lgamma(O.count(e) + 1) for e in set(O)) - LN2 * bits(O, s.p)
    def init(s, e, k=0):  # k-th start for the constants of a tree: its grid variants ranked by correlation with the response (cyclic)
        if e not in s.th0:
            V = variants(e, s.X) if nth(e) else [(None, ())]; c = [abs(np.corrcoef(v, s.z)[0, 1]) if np.ptp(v) > 0 else 0 for v, _ in V] if nth(e) else [0]
            s.th0[e] = [V[i][1] for i in np.argsort(-np.array(c), kind="stable")]
        return s.th0[e][k % len(s.th0[e])] if s.th0[e] else None
    def score(s, top, trees):
        """Log posterior of the graph (top, trees), up to p(y): a function of the graph only (NST fixed starts for its free constants; start d puts copy j of a tree at grid variant d + 4 j)."""
        trees = tuple(sorted(trees, key=repr)); lev, v = -INF, None
        for d in range(NST if any(map(nth, trees)) else 1):
            th0 = [s.init(e, d + 4 * trees[:i].count(e)) for i, e in enumerate(trees)]; l2, v2, _ = s.fit(top, trees, np.array([t for th in th0 for t in th], float)) if None not in th0 else (-INF, None, None)
            if l2 > lev or v is None: lev, v = l2, v2
        return State(top, trees, lev, s.lprior(top, trees), v)
