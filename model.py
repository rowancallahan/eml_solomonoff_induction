"""ONE model: posterior over EML graphs  p(G | y, noise) ~ p(G) p(y | G, noise).
  G = (top, S):  mu = a + sum_{k in S} b_k root_k   (top = 0)   or   mu = exp(a + sum b_k root_k) = eml(., 1)   (top = 1)
  root = tree over x_j with node types U, B (proven EML subgraphs), sc = c * ., sh = c + .  (c: a free real or a rational). S is a SET of canonical trees (commutative arguments sorted; one with free constants may repeat).
PRIOR  p(G) = P(top) P(K) K! prod_k P(root_k).  K! also when trees repeat: the orders of c equal trees are fewer by c!, but their constants have c! equal optima, of which the evidence counts one (notes/theory.md)
  All numbers below are the defaults of ONE table, PRIOR; the user changes any of them with prior = dict(...), checked by class Prior. Why this is a prior, and what is choice or approximation: notes/theory.md.
  1 top: 4/5 linear output, 1/5 exp output.
  2 K = number of roots: 2^-(K + 1).
  3 w = prior probability that a root is a plain input x_j, 1/p for each j. The one free choice: default 1/2 (SHARE), an argument of Model and fast. A larger w: more plain linear terms, fewer symbolic ones.
  4 Any other root: (1 - w) / (1 - W0) 2^-bits. W0 = .115 is the share the grammar itself gives to plain inputs, so w = W0 is the grammar without this choice.
  5 bits: LZ = 2.12 per symbol + its price: x_j 1 + log2 p; the constant 1: 2; operators BITS (eml 1, add, mul, exp, ln 2, .. , cube, neg 4). LZ makes the prices of the choices at a node sum to at most 1 (Kraft).
  6 A constant-free subtree seen before in G costs a pointer: LZ + 1 + log2(number seen).
  7 A constant c in sc / sh: free .42 bits, rational 2.09 + rat_bits; its value is paid for in the evidence.
  8 a, b_k: Zellner's g-prior with g = N, flat on a, 1 / sigma on the noise: 1/2 log N per b_k and, by Laplace, per free constant.
  9 Not in the prior: the intercept test on the reported equation (infer.Model.icept), and the condition that G is finite on the box of the inputs (infer.Model.finite).
 10 linear_only has its own prior over subsets (infer.Linear); w is not used there.
Noise is SET per run: normal N(mu, sigma) | lognormal LogN(ln mu, sigma) | poisson Poisson(mu). Evidence: closed form when the mean is linear (normal + top 0, lognormal + top 1), otherwise Gauss-Newton (LM) from a working-LS start + Laplace.
Model(X, y, noise, w, prior).score(top, trees).lp = log p(y | G, noise) + log p(G).  The search over graphs is infer.py."""
import numpy as np; from math import log, lgamma; from fractions import Fraction
from scipy.optimize import least_squares; from scipy.special import xlogy, gammaln
np.seterr(all="ignore"); LN2, INF = log(2), np.inf
BITS = dict(eml=1, add=2, mul=2, sub=2.5, div=2.5, sq=2.5, inv=3, sqrt=3, cube=4, exp=2, ln=2, sin=3.5, cos=3.5, neg=4, sc=2, sh=2)
U = dict(sq=lambda a: a * a, cube=lambda a: a ** 3, sqrt=np.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=np.exp, ln=np.log, sin=np.sin, cos=np.cos)
B = dict(add=np.add, sub=np.subtract, mul=np.multiply, div=np.divide, eml=lambda a, b: np.exp(a) - np.log(b))
COMM, RANK = ("add", "mul"), 1e-5
ZOP = sum(2. ** -b for b in BITS.values()); LZ = np.log2(1.25 + ZOP); RSUM = 1.061; CF, CR, NST = np.log2(4 / 3), 2 + np.log2(RSUM), 4
# Kraft: per node, leaves x_j 1/2 + '1' 1/4 + pointers <= 1/2 + ops ZOP, all / 2^LZ; a constant is free (3/4, CF bits) or rational (1/4, CR + rat_bits; sum_r 2^-rat_bits <= 1.061); NST starts per fit
SHARE, W0 = .5, 2. ** -(LZ + 1)  # prior share of plain inputs among the roots: the default w, and the grammar's own
PRIOR = dict(w=SHARE, exp_output=1 / 5, stop=1 / 2, free=3 / 4, rational=1 / 4, nest=0., g="N", plain=None, ends=None, background=0., bits={o: float(LZ + b) for o, b in ({"x": 1, "1": 2, "pointer": 1} | BITS).items()})
BGRID = (.1, .3, 1., 3., 10., 30., 100., 300.)  # variance of the background in units of the noise
class Prior:
    """The user's prior, every number of it; an entry left out keeps the default PRIOR.  w: share of plain inputs among the roots; exp_output: share of equations with the exp output; stop: P(K roots) = stop (1 - stop)^K;
    free, rational: shares of the two kinds of constants (a rational also pays rat_bits); bits: FULL code length of every symbol at a node, nothing is added (x and pointer: plus log2 of the number of candidates).
    nest: extra bits for every operator, or pointer to one, that stands inside another operator of the same root; c * . and c + . are not operators here and are looked through; the exp output does not count.
    g: scale of the g-prior on the coefficients: "N" (fixed), or "hyper": g has the prior 1 / (2 N) (1 + g / N)^-1.5 (hyper-g/n of Liang et al. 2008) and is integrated out; then the credible intervals do not widen artificially at low noise (post.py). Not for Poisson.
    plain, ends: w and stop by what they MEAN after the prior is made to sum to 1 (it loses mass in trees that never end and in pointers): plain = share of plain inputs among the roots, ends = P(no further root). Today's w = .5, stop = .5 are plain = .79, ends = .68; each replaces w or stop.
    background: share of the equations that come with a BACKGROUND, a small effect of every input, u_j ~ N(0, s^2 t / p) on standardised inputs, t uniform on BGRID (0: off). Used by background.py; normal noise, linear output only.
    Any table that passes the asserts is a valid prior: the sum over all equations is at most 1 (notes/theory.md)."""
    def __init__(s, **kw):
        assert set(kw) <= set(PRIOR) and set(kw.get("bits", {})) <= set(PRIOR["bits"]), f"unknown entry of the prior: {kw}"
        assert not {"w", "plain"} <= set(kw) and not {"stop", "ends"} <= set(kw), "give w or plain, stop or ends, not both"
        s.__dict__.update(PRIOR | kw); s.bits = PRIOR["bits"] | kw.get("bits", {}); k = s.symbolic(); assert 0 <= s.nest < INF, f"nest must be at least 0: {s.nest}"
        if s.plain is not None: assert 0 < s.plain < 1, s.plain; s.w = s.plain * k / (1 - s.plain + s.plain * k)
        r = s.w + (1 - s.w) * k
        if s.ends is not None: assert 1 - r < s.ends < 1, f"ends must lie between {1 - r:.3f} and 1 at this w"; s.stop = 1 - (1 - s.ends) / r
        s.plain, s.ends = s.w / r, 1 - (1 - s.stop) * r; q = s.w, s.exp_output, s.stop, s.free, s.rational; n = sum(2. ** -b for b in s.bits.values())
        assert all(0 < v < 1 for v in q), f"every share must lie strictly between 0 and 1: {q}"
        assert all(0 < b < INF for b in s.bits.values()), f"every code length must be positive and finite: {s.bits}"
        assert n <= 1 + 1e-12, f"the shares 2^-bits of the symbols sum to {n:.6f}, above 1: not a code"
        assert s.free + s.rational <= 1 + 1e-12, f"free + rational = {s.free + s.rational}, above 1"
        assert 0 <= s.background < 1, s.background; assert s.g in ("N", "hyper"), s.g; s.key = *q, s.nest, s.g, *sorted(s.bits.items()); s.W0 = 2. ** -s.bits["x"]; s.cf, s.cr, s.root = -np.log2(s.free), np.log2(RSUM) - np.log2(s.rational), -np.log2(1 - s.stop)
    def symbolic(s):  # what the trees other than plain inputs really sum to, as a share of what they could (no pointers): inside an operator m = leaf + c m + (u m + b m^2) / 2^nest, at the root the same without nest
        L = {o: 2. ** -b for o, b in s.bits.items()}; leaf = L["x"] + L["1"]; c = (L["sc"] + L["sh"]) * (s.free + s.rational); b = sum(L[o] for o in B); u = sum(L[o] for o in U); f = 2. ** -s.nest
        h = 1 - c - u * f; m = 2 * leaf / (h + np.sqrt(h * h - 4 * b * f * leaf)); return ((leaf + u * m + b * m * m) / (1 - c) - L["x"]) / (1 - L["x"])
rat_bits = lambda r: 1 + 2 * np.log2(float(abs(Fraction(r).numerator)) + 1) + 2 * np.log2(float(Fraction(r).denominator))
kids = lambda e: [c for c in e[1:] if isinstance(c, tuple)]
free = lambda e: e[0] in ("sc", "sh") and len(e) == 2
def skel(e): return e if e[0] in ("x", "1") else (e[0], *[skel(c) for c in kids(e)])  # structure with every constant freed
def nth(e): return free(e) + sum(nth(c) for c in kids(e))
def canon(e): return e if e[0] in ("x", "1") else (e[0], *(sorted(a, key=repr) if e[0] in COMM else a)) if (a := [canon(c) if isinstance(c, tuple) else c for c in e[1:]]) else e
def bits(trees, p, w, P=None):  # P: the Prior (None: the default); w: share of plain inputs among the roots (W0: the bare prices). Description length of the DAG under the Kraft-normalised code (+LZ per symbol); a constant-free subgraph seen before costs a pointer
    seen = set(); P = P or STD; L, W0 = P.bits, P.W0
    def b(e, inside=False):  # inside: below an operator
        if e[0] in ("x", "1"): return L["x"] + np.log2(p) if e[0] == "x" else L["1"]
        if e in seen: return L["pointer"] + np.log2(len(seen)) + P.nest * inside
        if not nth(e): seen.add(e)
        c = e[0] in ("sc", "sh")
        return L[e[0]] + (P.nest * inside if not c else P.cf if len(e) == 2 else P.cr + rat_bits(e[2])) + sum(b(k, inside or not c) for k in kids(e))
    return sum(b(e) + (np.log2(W0 / w) if e[0] == "x" else np.log2((1 - W0) / (1 - w))) for e in trees)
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
def boxes(e, L, H, ix, th):  # box() for many boxes at once: L, H = (boxes, used inputs), ix = column of an input -> lower, upper, finite so far (the same rules, the same operations)
    if e[0] in ("x", "1"): return (L[:, ix[e[1]]], H[:, ix[e[1]]], True) if e[0] == "x" else (np.ones(len(L)), np.ones(len(L)), True)
    o = e[0]; k = (next(th) if free(e) else float(e[2])) if o in ("sc", "sh") else 0; A = [boxes(c, L, H, ix, th) for c in kids(e)]; (a, b, g), (c, d, g2) = A[0], A[-1]; hp = np.pi / 2
    pr = lambda a, b, c, d: (np.minimum(np.minimum(a * c, a * d), np.minimum(b * c, b * d)), np.maximum(np.maximum(a * c, a * d), np.maximum(b * c, b * d)))
    sn = lambda a, b: (np.where(np.ceil((a + hp) / (2 * np.pi)) <= np.floor((b + hp) / (2 * np.pi)), -1., np.minimum(np.sin(a), np.sin(b))), np.where(np.ceil((a - hp) / (2 * np.pi)) <= np.floor((b - hp) / (2 * np.pi)), 1., np.maximum(np.sin(a), np.sin(b))))
    bad = dict(ln=lambda: a <= 0, sqrt=lambda: a < 0, inv=lambda: (a <= 0) & (0 <= b), div=lambda: (c <= 0) & (0 <= d), eml=lambda: (c <= 0) | (b > 700), exp=lambda: b > 700).get(o, lambda: False)()
    g = g & g2 & ~bad & np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
    lo, hi = dict(sq=lambda: (np.where((a <= 0) & (0 <= b), 0., np.minimum(a * a, b * b)), np.maximum(a * a, b * b)), cube=lambda: (a ** 3, b ** 3), sqrt=lambda: (a ** .5, b ** .5), inv=lambda: (1 / b, 1 / a), neg=lambda: (-b, -a), exp=lambda: (np.exp(a), np.exp(b)),
                  ln=lambda: (np.log(a), np.log(b)), sin=lambda: sn(a, b), cos=lambda: sn(a + hp, b + hp), sc=lambda: (np.minimum(k * a, k * b), np.maximum(k * a, k * b)), sh=lambda: (k + a, k + b), add=lambda: (a + c, b + d), sub=lambda: (a - d, b - c),
                  mul=lambda: pr(a, b, c, d), div=lambda: pr(a, b, 1 / d, 1 / c), eml=lambda: (np.exp(a) - np.log(d), np.exp(b) - np.log(c)))[o](); return lo, hi, g
def finite(e, lo, hi, th, cap=2000):  # is the tree proven finite on the whole box? Where the interval test fails (it takes two copies of an input as independent), halve the box along one used input and test both halves;
    """true only if every cell passes; a pole always sits in a failing cell (they are closed), so it runs into the depth limit or the cap. All cells of one depth are tested at once. The verdict is that of the
    one-cell-at-a-time search with at most cap cells in hand: false at the first failing cell at depth 12 per input, or at the failing cell number f + 1 with 2 f + 3 > cap (the order of the cells does not enter)."""
    u = sorted({sub(e, q)[1] for q in nodes(e) if sub(e, q)[0] == "x"}); ix = {j: i for i, j in enumerate(u)}; L, H = (np.array(v, float)[u][None] for v in (lo, hi)); w = H[0] - L[0] + 1e-300; f = 0
    for d in range(12 * len(u) + 1):
        with np.errstate(all="ignore"): bad = ~np.broadcast_to(np.asarray(boxes(e, L, H, ix, iter(th))[2], bool), len(L))
        n = int(bad.sum())
        if not n: return True
        if not u or d >= 12 * len(u) or 2 * (f + n - 1) + 3 > cap: return False
        f += n; l, h = L[bad], H[bad]; j = np.argmax((h - l) / w, 1); r = np.arange(n); a, b = h.copy(), l.copy(); a[r, j] = b[r, j] = (l[r, j] + h[r, j]) / 2; L, H = np.r_[l, b], np.r_[a, h]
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
STD = Prior()
def hyper(N, nu, d, eps, n=400):  # g ~ hyper-g/n; nu: observations less the integrated constants, d: coefficients, eps = rss / tss -> nodes g, their posterior weights, log evidence relative to no coefficients
    t = np.linspace(np.log(1e-3), np.log(1e4 * N * (1 + 1 / eps)), n); g = np.exp(t); l = t - np.log(2 * N) - 1.5 * np.log1p(g / N) + (nu - d) / 2 * np.log1p(g) - nu / 2 * np.log1p(g * eps); W = np.exp(l - l.max()); W[[0, -1]] /= 2; return g, W / W.sum(), l.max() + np.log(W.sum() * (t[1] - t[0]))
class State:
    def __init__(s, top, trees, lev, lpr, v): s.top, s.trees, s.lev, s.lpr, s.v, s.lp = top, trees, lev, lpr, v, lev + lpr
    def items(s):  # [(tree, its fitted constants)]
        i = np.cumsum([1 + len(s.trees)] + [nth(e) for e in s.trees]); return [(e, tuple(s.v[i[k]:i[k + 1]])) for k, e in enumerate(s.trees)]
class Model:
    def __init__(s, X, y, noise="normal", w=SHARE, prior={}):
        assert w == SHARE or not {"w", "plain"} & set(prior), "w is given twice"; s.P = Prior(**(prior if {"w", "plain"} & set(prior) else {"w": w} | prior)); s.X, s.y, s.noise, s.w, s.th0 = X, np.asarray(y, float), noise, s.P.w, {}; s.N, s.p = N, p = X.shape
        assert noise in ("normal", "lognormal", "poisson") and (noise == "normal" or y.min() >= (noise == "lognormal") * 1e-300)
        s.z = np.log(s.y) if noise == "lognormal" else s.y; zc = s.z - s.z.mean(); s.zz = zc @ zc; s.big = 1e3 * np.sqrt(s.zz)
        s.c0 = np.sum(xlogy(s.y, s.y) - s.y - gammaln(s.y + 1)) if noise == "poisson" else \
            lgamma((N - 1) / 2) - (N - 1) / 2 * np.log(np.pi * s.zz) - np.log(N) / 2 - (np.log(s.y).sum() if noise == "lognormal" else 0)
        s.H, s.yl, s.zl = None, s.y, s.z  # H: whitening matrix of a background (background.py), None: none; yl, zl: the data that starts and proposals look at
    def wh(s, F): return F if s.H is None else F @ s.H  # columns as rows of F (last axis: data rows)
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
        if s.P.g == "hyper": return s.c0 + hyper(s.N, s.N - 1, d, max(rss / s.zz, 1e-15))[2] if d else s.c0
        return s.c0 + (s.N - 1 - d) / 2 * np.log1p(s.N) - (s.N - 1) / 2 * np.log1p(s.N * rss / s.zz)
    def design(s, trees, th, X=None): it = iter(th); X = s.X if X is None else X; return np.column_stack([np.ones(len(X))] + [ev(e, X, it) for e in trees])
    def fit(s, top, trees, th0, tol=1e-9, a=1):  # -> log evidence, v = (a, b, theta), Jacobian of the residuals at v; a = 0: without the intercept, v = (b, theta)
        K, n = len(trees), len(th0); L = K + a; nt = [nth(e) for e in trees]; cut = np.cumsum([0] + nt); D = s.wh(s.design(trees, th0)[:, 1 - a:].T).T; own = np.repeat(range(K), nt); at = [np.array(th0, float)]
        if top and s.H is not None: return -INF, None, None  # exp output has no background: outside this prior
        if not (np.isfinite(D).all() and np.abs(D).max() < 1e12): return -INF, None, None
        def des(th):  # D is kept at the last constants asked for (f and jac meet at the same point); only the columns with free constants change
            if not np.array_equal(th, at[0]):
                for k in set(own): D[:, a + k] = s.wh(ev(trees[k], s.X, iter(th[cut[k]:cut[k + 1]])))
                at[0] = th.copy()
            return D
        f = lambda v: s.res(top, des(v[L:]) @ v[:L])
        def jac(v):  # d res / d eta elementwise by a difference; linear part exact; one evaluation of its own tree per free constant
            c, th = v[:L], v[L:]; eta = des(th) @ c; h = 1e-7 * (1 + np.abs(eta)); g = (s.res(top, eta + h) - s.res(top, eta)) / h; J = np.empty((s.N, len(v))); J[:, :L] = g[:, None] * D
            for i, k in enumerate(own): t2 = th[cut[k]:cut[k + 1]].copy(); hi = 1e-7 * (1 + abs(th[i])); t2[i - cut[k]] += hi; d = D[:, a + k].copy(); D[:, a + k] = s.wh(ev(trees[k], s.X, iter(t2))); J[:, L + i] = g * (D @ c - eta) / hi; D[:, a + k] = d
            return J
        w, t = s.work(top); sw = np.sqrt(w); v = np.r_[np.linalg.lstsq(D * sw[:, None], t * sw, rcond=None)[0], th0]
        if n or (s.noise, top) not in (("normal", 0), ("lognormal", 1)): v = least_squares(f, v, jac, method="lm", xtol=tol, ftol=tol, gtol=tol, max_nfev=(40 if tol > 1e-12 else 400) * (len(v) + 1)).x
        rr, J = f(v), jac(v); nJ = np.linalg.norm(J, axis=0)
        if not (np.isfinite(J).all() and (nJ > 0).all() and (np.abs(rr) < s.big).all()): return -INF, v, J
        sv = np.linalg.svd(J / nJ, compute_uv=False); return (s.lev(rr @ rr, K + n) if sv[-1] > RANK * sv[0] else -INF), v, J
    def lprior(s, top, trees):  # trees: sorted tuple (a multiset: a tree with free constants may repeat)
        K = len(trees); return lgamma(K + 1) + log(s.P.stop) + log(s.P.exp_output if top else 1 - s.P.exp_output) - LN2 * (K * s.P.root + bits(trees, s.p, s.w, s.P))
    def init(s, e, k=0):  # k-th start for the constants of a tree: its grid variants ranked by correlation with the response (cyclic)
        if e not in s.th0:
            V = variants(e, s.X) if nth(e) else [(None, ())]; c = [abs(np.corrcoef(v, s.zl)[0, 1]) if np.ptp(v) > 0 else 0 for v, _ in V] if nth(e) else [0]
            s.th0[e] = [V[i][1] for i in np.argsort(-np.array(c), kind="stable")]
        return s.th0[e][k % len(s.th0[e])] if s.th0[e] else None
    def score(s, top, trees):
        """Log posterior of the graph (top, trees), up to p(y): a function of the graph only (NST fixed starts for its free constants; start d puts copy j of a tree at grid variant d + 4 j)."""
        trees = tuple(sorted(trees, key=repr)); lev, v = -INF, None
        for d in range(NST if any(map(nth, trees)) else 1):
            th0 = [s.init(e, d + 4 * trees[:i].count(e)) for i, e in enumerate(trees)]; l2, v2, _ = s.fit(top, trees, np.array([t for th in th0 for t in th], float)) if None not in th0 else (-INF, None, None)
            if l2 > lev or v is None: lev, v = l2, v2
        return State(top, trees, lev, s.lprior(top, trees), v)
