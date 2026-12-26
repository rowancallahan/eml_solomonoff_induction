"""The derivation of notes/theory_pure.md, checked: random eml networks -> names -> numbers -> the top -> equal functions = the prior of model.py (about 5 s).  python check_path.py"""
import numpy as np, cmath; from math import log, log2, lgamma, sqrt
import model as M
r = np.random.default_rng(1); B, L2 = M.PRIOR["bits"], log(2)
# templates: reverse Polish, E = eml(left, right) = exp(left) - ln(right); a, b = arguments
f = lambda t, a="a", b="b": "".join({"a": a, "b": b}.get(c, c) for c in t)
LN = "11aE1EE"; SUB = LN + "b1EE"; NEG = "111a1EEE1EE11E1EE"; MUL = "1111bEE1EEaE1EE1E"; DIV = "111bEE1EE1aE1EE1E"; INV = "111aEE1EE11E1EE1E"; EXP = "a1E"; ADD = f(SUB, "a", f(NEG, "b")); M1 = "11111EEE1EE11E1EE"; TWO = f(SUB, "1", M1)
I = f(NEG, f(EXP, f(DIV, f(LN, M1), TWO))); EIX = f(EXP, f(MUL, "a", I)); SQ = f(MUL, "a", "a")
W = dict(exp=EXP, ln=LN, add=ADD, sub=SUB, mul=MUL, div=DIV, neg=NEG, inv=INV, sq=SQ, cube=f(MUL, "a", SQ), sqrt=f(EXP, f(DIV, LN, TWO)), sin=f(DIV, f(SUB, EIX, f(INV, EIX)), f(MUL, TWO, I)), cos=f(DIV, f(ADD, EIX, f(INV, EIX)), TWO))
def net(s, v):  # value of a written-out network, complex numbers, principal logarithm
    st = []
    for c in s:
        if c == "E": q = st.pop(); st.append(cmath.exp(st.pop()) - cmath.log(q))
        else: st.append(1 + 0j if c == "1" else complex(v[c]))
    assert len(st) == 1; return st[0]
for o, t in W.items():
    for a, b in ((.7, 1.3), (2.2, .4), (1.9, 3.1)): v = net(t, dict(a=a, b=b)); w = M.U[o](a) if o in M.U else M.B[o](a, b); assert abs(v - w) < 1e-8, (o, v, w)
print("1 every word is an eml network: values agree")
# STEP 0  one coin per place: eml node or leaf; leaf: one of p + 1.  Total probability of all finite networks = 1, P(at most n nodes) by the Catalan numbers
leaf = lambda p: 1 + log2(p + 1); L0 = lambda s, p: s.count("E") + (len(s) - s.count("E")) * leaf(p)
c, tot = 1., 0.
for n in range(200000): tot += c / 2 ** 1; c *= (2 * (2 * n + 1) / (n + 2)) / 4  # Catalan(n) 2^-(2n+1): the p + 1 labels of a leaf sum out
print(f"0 networks of at most 200,000 nodes hold {tot:.4f} of the probability, tail 1/sqrt(pi n) = {1 / sqrt(np.pi * 2e5):.4f}"); assert abs(1 - tot - 1 / sqrt(np.pi * 2e5)) < 1e-4
# STEP 1  price of a pattern in eml = its own nodes and ones; reward r = that - the price in our table
own = lambda o, p: W[o].count("E") + W[o].count("1") * leaf(p)
print("1 word: nodes, times it uses its argument(s); eml price at 3 / 100 inputs; our price; reward at 3 / 100")
for o in W: print(f"| {o} | {W[o].count('E')} | {W[o].count('a')}{', %d' % W[o].count('b') if 'b' in W[o] else ''} | {own(o, 3):.0f} / {own(o, 100):.0f} | {B[o]:.1f} | {own(o, 3) - B[o]:+.0f} / {own(o, 100) - B[o]:+.0f} |")
for p in (3, 100): print(f"  p {p}: eml 1 -> {B['eml']:.2f}, input {leaf(p):.2f} -> {B['x'] + log2(p):.2f}, one {leaf(p):.2f} -> {B['1']:.2f}")
print("  all shares of today's table sum to", round(sum(2 ** -b for b in B.values()), 9))
# a reward alone cannot be normalised: with share e more for a word of one argument, m = 1/2 + e m + m^2 / 2 has no real solution
for e in (1e-6, .01, .1): assert (1 - e) ** 2 - 1 < 0
fee = log2(.5 + .25 + .5 + sum(2. ** -v for v in M.BITS.values())); assert abs(fee - (B["eml"] - 1)) < 1e-12; print(f"  fee that pays for the names: {fee:.2f} bits per symbol")
# THE PATH on random equations: written out -> rewards -> top -> model.py
LET = "cdfghijk"  # inputs; not a, b, E, which the templates use
def tree(d, p):
    if d == 0 or r.random() < .35: return ("x", int(r.integers(p))) if r.random() < .8 else ("1",)
    o = r.choice([*M.U, *M.B]); return (str(o), *[tree(d - 1, p) for _ in range(2 if o in M.B else 1)])
KD = lambda e: [c for c in e[1:] if isinstance(c, tuple)]
def out(e):  # written out in full
    if e[0] in ("x", "1"): return LET[e[1]] if e[0] == "x" else "1"
    k = [out(c) for c in KD(e)]; return k[0] + k[1] + "E" if e[0] == "eml" else f(W[e[0]], *k)
def moved(e, p, seen):  # bits taken off L0 of the written-out network: symbol rewards, repeated arguments, parts met before
    if e[0] in ("x", "1"): return leaf(p) - (B["x"] + log2(p) if e[0] == "x" else B["1"])
    if e in seen: return L0(out(e), p) - B["pointer"] - log2(len(seen))
    seen.add(e); o = e[0]; k = KD(e); t = W[o] if o != "eml" else "abE"
    return t.count("E") + t.count("1") * leaf(p) - B[o] + sum((t.count(v) - 1) * L0(out(c), p) + moved(c, p, seen) for v, c in zip("ab", k))
n, far, ratio = 0, 0., 0.
while n < 500:
    p = int(r.integers(2, 9)); K = int(r.integers(0, 4)); top = int(r.random() < .3); T = tuple(sorted({M.canon(tree(3, p)) for _ in range(K)}, key=repr)); K = len(T)
    if sum(len(repr(t)) for t in T) > 400 or any(len(out(t)) > 1e6 for t in T): continue
    seen = set(); l0 = sum(L0(out(t), p) for t in T); l1 = l0 - sum(moved(t, p, seen) for t in T)  # steps 0 and 1
    l3 = l1 + (K + 1) - lgamma(K + 1) / L2 + sum(-log2(.5 / M.W0) if t[0] == "x" else log2((1 - M.W0) / .5) for t in T) + (log2(5) if top else log2(5 / 4))  # steps 3 and 4 (the K! orders)
    m = object.__new__(M.Model); m.P, m.p, m.w = M.STD, p, .5; assert abs(-l3 * L2 - m.lprior(top, T)) < 1e-6 * (1 + l0 * 1e-6), (T, l3, m.lprior(top, T) / L2); n += 1; far = max(far, l0 - l3)
print(f"P path: 500 random equations, length after the steps = model.py; largest distance moved {far:.0f} bits")
# the end formula with fractions and free numbers inside terms, from the text's prices alone
from fractions import Fraction as Q
FEE = 2.1151; PR = dict(eml=1, add=2, mul=2, exp=2, ln=2, sub=2.5, div=2.5, sq=2.5, inv=3, sqrt=3, sin=3.5, cos=3.5, cube=4, neg=4)
def tc(d, p):
    if d and r.random() < .3: return (str(r.choice(["sc", "sh"])), tc(d - 1, p)) + (() if r.random() < .5 else (str(Q(int(r.integers(1, 9)), int(r.integers(1, 9)))),))
    if d == 0 or r.random() < .3: return ("x", int(r.integers(p))) if r.random() < .8 else ("1",)
    o = str(r.choice(list(PR))); return (o, *[tc(d - 1, p) for _ in range(2 if o in M.B else 1)])
def fr(e): return (e[0] in ("sc", "sh") and len(e) == 2) or any(fr(c) for c in KD(e))  # holds a free number
def text(e, p, seen):
    if e[0] == "x": return FEE + 1 + log2(p)
    if e[0] == "1": return FEE + 2
    if e in seen: return FEE + 1 + log2(len(seen))
    if not fr(e): seen.add(e)
    c = e[0] in ("sc", "sh"); a = (FEE + 2 + (log2(4 / 3) if len(e) == 2 else 2.0854 + 1 + 2 * log2(Q(e[2]).numerator + 1) + 2 * log2(Q(e[2]).denominator))) if c else FEE + PR[e[0]]
    return a + sum(text(q, p, seen) for q in KD(e))
h = [0, 0, 0]
for _ in range(1000):
    p = int(r.integers(1, 9)); top = int(r.random() < .3); T = tuple(sorted({M.canon(tc(3, p)) for _ in range(int(r.integers(1, 4)))}, key=repr)); K = len(T); seen = set()
    L = K + 1 - lgamma(K + 1) / L2 + (log2(5) if top else log2(5 / 4)) + sum(1 + log2(p) if t[0] == "x" else log2((1 - 2 ** -(FEE + 1)) / .5) + text(t, p, seen) for t in T)
    m = object.__new__(M.Model); m.P, m.p, m.w = M.STD, p, .5; assert abs(L + m.lprior(top, T) / L2) < .01, (T, L, m.lprior(top, T) / L2); h[0] += any(map(fr, T)); h[1] += "sc" in repr(T) or "sh" in repr(T); h[2] += 1
print(f"P end formula from the printed prices = model.py within .01 bits: {h[2]} equations, {h[1]} with numbers inside terms, {h[0]} of them free")
# step 3 against the words of steps 1 and 2: a + b1 t1 + .. written with 'add', 'c *', 'c +' as one tree
for K in range(1, 5):
    T = [("x", j) for j in range(K)]; e = ("sc", T[0])
    for t in T[1:]: e = ("add", ("sc", t), e)
    a = M.bits([("sh", e)], 9, M.W0) ; b = M.bits(T, 9, M.W0) + K + 1; assert abs(a - b - ((B["add"] + B["sc"] + M.STD.cf - 1) * K + M.STD.cf - 1 + B["sh"] - B["add"])) < 1e-9
    print(f"3 sum of {K}: {a:.1f} bits as one tree, {b:.1f} at the top: {(a - b):.1f} less")
# every pure network is still possible, and got at most 1.42 L0 + 3.2 bits longer
def pure(p):  # sizes do not matter for the bound; share .45 of nodes keeps them printable
    if r.random() > .45: return ("x", int(r.integers(p))) if r.random() < p / (p + 1) else ("1",)
    return ("eml", pure(p), pure(p))
bad = -9.
for _ in range(3000):
    p = int(r.integers(1, 9)); e = pure(p)
    if e[0] == "eml" and len(repr(e)) < 5000: l = L0(out(e), p); q = 2 + log2(5 / 4) + M.bits([e], p, .5); bad = max(bad, q - 2.42 * l - 3.2); assert q <= l + fee * (2 * out(e).count('E') + 1) + 3.15
print(f"0 -> end, pure networks: longest excess over 2.42 L0 + 3.2: {bad:.1f} (must be <= 0)"); assert bad <= 0
# step 2: fractions with denominator n, weights of a density, give the integral of a bounded continuous evidence in the limit
g = lambda c: np.exp(-8 * (np.sin(3 * c) - .4) ** 2); d = lambda c: np.exp(-c * c / 2) / sqrt(2 * np.pi); u = np.linspace(-9, 9, 2000001); full = np.sum(g(u) * d(u)) * (u[1] - u[0])
print("2 sum over fractions - integral, denominators 1, 2, 4, 8:", [f"{sum(g(k / n) * d(k / n) for k in range(-9 * n, 9 * n + 1)) / sum(d(k / n) for k in range(-9 * n, 9 * n + 1)) - full:+.1e}" for n in (1, 2, 4, 8)])
# the three exact or closed evidence formulas of the text = model.py
from scipy.special import gammaln
N = 50; X = r.uniform(.5, 2.5, (N, 3)); mu = 1 + X[:, 0] + .5 * X[:, 1]; T = (("sin", ("x", 2)), ("x", 0), ("x", 1)); D = np.c_[np.ones(N), np.sin(X[:, 2]), X[:, 0], X[:, 1]]
def F(z): e = z - D @ np.linalg.lstsq(D, z, rcond=None)[0]; t = ((z - z.mean()) ** 2).sum(); return lgamma((N - 1) / 2) - (N - 1) / 2 * log(np.pi * t) - log(N) / 2 + (N - 1 - 3) / 2 * np.log1p(N) - (N - 1) / 2 * np.log1p(N * (e @ e) / t)
y = mu + .3 * r.normal(size=N); assert abs(M.Model(X, y).score(0, T).lev - F(y)) < 1e-8
y = np.exp(mu + .3 * r.normal(size=N)); assert abs(M.Model(X, y, "lognormal").score(1, T).lev - F(np.log(y)) + np.log(y).sum()) < 1e-8
y = r.poisson(np.exp(mu)).astype(float); q = M.Model(X, y, "poisson").score(1, T); m = np.exp(D @ q.v); assert abs(q.lev - (y * np.log(m) - m - gammaln(y + 1)).sum() + 2 * log(N)) < 1e-6
print("E evidence formulas = model.py: normal, normal on ln y with exp, counts with exp")
print("all asserts passed")
