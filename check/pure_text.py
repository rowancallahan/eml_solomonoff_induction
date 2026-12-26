"""Part 4a: claims of notes/theory_pure.md (77b1524) recomputed from its text; model.py only where the page speaks of the program.  Seeds 7440000-7440009."""
import os, sys, math, itertools, numpy as np
from fractions import Fraction
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import model as M
F = 2.12; raw = {"eml": 1, "add": 2, "mul": 2, "exp": 2, "ln": 2, "sub": 2.5, "div": 2.5, "sq": 2.5, "inv": 3, "sqrt": 3, "sin": 3.5, "cos": 3.5, "cube": 4, "neg": 4, "sc": 2, "sh": 2, "1": 2, "x": 1, "ptr": 1}
lz = math.log2(sum(2. ** -v for v in raw.values())); pr = {k: v + lz for k, v in raw.items()}; print("fee: page 2.12, log2 of the sum of raw shares %.4f" % lz); l2 = math.log2
ar = {"eml": 2, "add": 2, "mul": 2, "sub": 2, "div": 2}; OPS = [k for k in raw if k not in ("1", "x", "ptr")]
def tree(r, p, d, free=True):
    if d == 0 or r.random() < .25: return ("x", int(r.integers(p))) if r.random() < .8 else ("1",)
    o = OPS[r.integers(len(OPS))]; o = o if free or o not in ("sc", "sh") else "exp"
    if o in ("sc", "sh"): return (o, tree(r, p, d - 1)) if r.random() < .5 else (o, tree(r, p, d - 1), Fraction(int(r.integers(1, 9)) * int(r.choice((-1, 1))), int(r.integers(1, 7))))
    return (o, *[tree(r, p, d - 1, free) for _ in range(ar.get(o, 1))])
sub = lambda e: [c for c in e[1:] if isinstance(c, tuple)]; isfree = lambda e: e[0] in ("sc", "sh") and len(e) == 2 or any(map(isfree, sub(e)))
def cost(terms, p):  # the page: prices, fraction, free number, parts met before (operators only: the page does not say so)
    seen = []; W0 = 2 ** -pr["x"]
    def b(e):
        if e[0] in ("x", "1"): return pr["x"] + l2(p) if e[0] == "x" else pr["1"]
        if e in seen: return pr["ptr"] + l2(len(seen))
        if not isfree(e): seen.append(e)
        num = 0 if e[0] not in ("sc", "sh") else l2(4 / 3) if len(e) == 2 else 2 + l2(1.061) + 1 + 2 * l2(abs(e[2].numerator) + 1) + 2 * l2(e[2].denominator)
        return pr[e[0]] + num + sum(map(b, sub(e)))
    return sum(1 + l2(p) if t[0] == "x" else b(t) + 1 + l2(1 - W0) for t in terms)
def L(terms, top, p): K = len(terms); return K + 1 - l2(math.factorial(K)) + (l2(5) if top else l2(5 / 4)) + cost(terms, p)
r = np.random.default_rng(7440000); D = []; nf = nr = np_ = 0
for i in range(3000):
    p = int(r.integers(1, 9)); T = [M.canon(tree(r, p, 3)) for _ in range(r.integers(0, 4))]
    if T and r.random() < .4: T.append(M.canon(("ln", T[0])))
    T = sorted(T, key=repr); top = int(r.integers(2)); D.append(abs(-L(T, top, p) * math.log(2) - M.Model(np.ones((3, p)), np.arange(3.)).lprior(top, T))); s = str(T); nf += any(map(isfree, T)); nr += "Fraction" in s
print("end formula against lprior: 3000 equations, %d with a free number, %d with a fraction: largest difference %.1e nats" % (nf, nr, max(D)))
# start: total and tail
c = 0.; a = .5
for n in range(20001):
    c += a; a *= (2 * n + 1) * (2 * n + 2) / ((n + 1) * (n + 2)) / 4   # Catalan(n) 2^-(2n+1)
    if n in (100, 20000): print("start, networks up to %d nodes: %.5f, page %.5f" % (n, c, 1 - 1 / math.sqrt(math.pi * n)))
# identity for L1: words = (nodes, ones, uses of each argument)
WORDS = {"exp": (1, 1, (1,)), "ln": (3, 3, (1,)), "sub": (5, 4, (1, 1)), "mul": (8, 7, (1, 1)), "sq": (8, 7, (2,)), "cube": (16, 14, (3,)), "sin": (183, 182, (2,))}
def rnd(d): return "x" if d == 0 or r.random() < .2 else (lambda w: (w, *[rnd(d - 1) for _ in WORDS[w][2]]))(list(WORDS)[r.integers(len(WORDS))])
def pure(e): n, o, u = ((0, 0, ()) if e == "x" else WORDS[e[0]]); return (0, 1) if e == "x" else tuple(np.array((n, o)) + sum(k * np.array(pure(a)) for k, a in zip(u, e[1:])))
L0 = lambda e, p: pure(e)[0] + (pure(e)[1]) * (1 + l2(p + 1)); w = 0.
def L1(e, p): return pr["x"] + l2(p) if e == "x" else pr[e[0]] + sum(L1(a, p) for a in e[1:])
def rew(e, p): return 1 + l2(p + 1) - pr["x"] - l2(p) if e == "x" else WORDS[e[0]][0] + WORDS[e[0]][1] * (1 + l2(p + 1)) - pr[e[0]] + sum((k - 1) * L0(a, p) + rew(a, p) for k, a in zip(WORDS[e[0]][2], e[1:]))
for _ in range(500): e = rnd(4); w = max(w, abs(L1(e, 3) - L0(e, 3) + rew(e, 3)) / (1 + L0(e, 3)))
print("identity of step 1: 500 random spellings, largest relative difference %.1e" % w)
w = max((min(2 * n + 1, 10 ** 9) * 0 + n * pr["eml"] + (n + 1 - k) * pr["1"] + k * (pr["x"] + l2(p)) + 2 + l2(5 / 4) + 1 + l2(1 - 2 ** -pr["x"])) - 2.42 * (n + (n + 1) * (1 + l2(p + 1))) - 3.2 for n in range(1, 200) for k in (0, 1, n + 1) for p in (1, 2, 3, 10, 1000))
print("bound L_end <= 2.42 L0 + 3.2: largest excess %.2f bits (must be <= 0)" % w)
# step 2: a continuous proper density for which the weights at fractions have no finite sum
f = lambda c: sum(max(0., 1 - abs(c - j) * 4. ** j) for j in range(1, 40)); print("step 2, spikes of height 1 and width 4^-j at the integers j: integral %.4f; sum of f(i / n) over 0 < i / n <= 10, 20, 39 at n = 7: %.1f %.1f %.1f, no limit" % (sum(4. ** -j for j in range(1, 40)), *[sum(f(i / 7) for i in range(1, 7 * m + 1)) for m in (10, 20, 39)]))
# step 1 / 4: K! times the sorted order against the sum over orders
w = (0, None, None); p = 2
for A, B in itertools.combinations([M.canon(t) for t in {repr(tree(r, 2, 3, False)): tree(r, 2, 3, False) for _ in range(1)}.values()] + [M.canon(t) for t in [tree(np.random.default_rng([7440001, i]), 2, 3, False) for i in range(900)] if t[0] not in ("x", "1")], 2):
    if len(repr(A)) + len(repr(B)) > 120: continue
    S = sorted((A, B), key=repr); d = 2 * 2 ** -cost(S, p) / (2 ** -cost(S, p) + 2 ** -cost(S[::-1], p)); w = max(w, (d, S, None), key=lambda q: q[0])
print("K! x sorted order / sum over the orders: up to %.2f, e.g. %s" % (w[0], " + ".join(map(M.show, w[1]))))
print("complex or real: x1 - x2 = eml(ln x1, exp x2) with ln z = eml(1, eml(eml(1, z), 1)); x1 = -2, x2 = 1")
one = ("1",); lnn = lambda z: ("eml", one, ("eml", ("eml", one, z), one)); T = ("eml", lnn(("x", 0)), ("eml", ("x", 1), one)); X = np.array([[-2., 1.]])
def cx(e): return X[0, e[1]] + 0j if e[0] == "x" else 1 + 0j if e[0] == "1" else np.exp(cx(e[1])) - np.log(cx(e[2]))
print("  complex: %s; model.ev: %s; the word sub: %s" % (np.round(cx(T), 6), M.ev(T, X, None)[0], M.ev(("sub", ("x", 0), ("x", 1)), X, None)[0]))
