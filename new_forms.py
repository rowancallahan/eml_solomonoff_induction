"""40 function forms that are not in the classic list (bench_classic.T), written down before any method was run on them. Never tune on these.
name -> (f(columns), box, [(top, roots)] encodings of the form in v2's node types, constants free).  Input counts as in the classic list: 15 / 13 / 10 / 2 with 1 / 2 / 3 / 4 inputs.
usage: python new_forms.py  -> truth bits of both lists, checks that every encoding is the function and that no new form is a classic form up to a + b f"""
import numpy as np
from fractions import Fraction as F
x = [("x", j) for j in range(4)]; a, b, c, d = x; op = lambda o: lambda *t: (o, *t)
sq, cu, inv, sr, ex, ln, sn, cs, sc, sh, mul, div, add, sub = map(op, ("sq", "cube", "inv", "sqrt", "exp", "ln", "sin", "cos", "sc", "sh", "mul", "div", "add", "sub"))
A, W, P, T = (.5, 3), (1, 5), (.2, 6), (0, 6); s, e, l, q = np.sin, np.exp, np.log, np.sqrt
NEW = {
 "N01 log wind profile": (lambda z: 2.3 * l(z) + 5.2, [P], [(0, [ln(a)])]),
 "N02 braking distance": (lambda v: 1.7 + .62 * v ** 2, [A], [(0, [sq(a)])]),
 "N03 cos x + offset": (lambda t: 1.4 + .85 * np.cos(t), [T], [(0, [cs(a)])]),
 "N04 stretched exponential": (lambda t: 3.7 * e(-1.3 * q(t)), [P], [(1, [sr(a)])]),
 "N05 cubic + offset": (lambda v: 2.4 + .37 * v ** 3, [A], [(0, [cu(a)])]),
 "N06 Antoine": (lambda t: 6.1 * e(-5.3 / (1.6 + t)), [W], [(1, [inv(sh(a))])]),
 "N07 Weber-Fechner": (lambda t: 1.9 * l(1 + t / .7), [P], [(0, [ln(sh(a))])]),
 "N08 sine wave": (lambda t: 1.6 * s(2.3 * t), [T], [(0, [sn(sc(a))])]),
 "N09 hyperbola": (lambda t: 1.2 * q(1.7 + t ** 2), [P], [(0, [sr(sh(sq(a)))])]),
 "N10 Gaussian peak": (lambda t: 4.3 * e(-(t - 2.6) ** 2 / 1.9), [P], [(1, [sq(sh(a))]), (1, [a, sq(a)])]),
 "N11 Ricker": (lambda t: 2.7 * t * e(-.65 * t), [P], [(1, [a, ln(a)])]),
 "N12 chirp": (lambda t: 1.8 * s(.55 * t ** 2), [(0, 4)], [(0, [sn(sc(sq(a)))])]),
 "N13 softplus": (lambda t: 1.3 * l(2.8 + e(1.4 * t)), [(-3, 4)], [(0, [ln(sh(ex(sc(a))))])]),
 "N14 Lennard-Jones 12-6": (lambda r: 4.6 * (r ** -12. - r ** -6.), [(1, 2)], [(0, [inv(sq(cu(a))), inv(sq(sq(cu(a))))]), (0, [inv(cu(sq(a))), sq(inv(cu(sq(a))))])]),
 "N15 two tones": (lambda t: 1.3 * s(1.45 * t) + .8 * np.cos(3.1 * t), [T], [(0, [sn(sc(a)), cs(sc(a))])]),
 "N16 density": (lambda m, V: 3.3 * m / V, [A, A], [(0, [div(a, b)])]),
 "N17 Beer-Lambert": (lambda c_, L: 5.4 * e(-.42 * c_ * L), [A, A], [(1, [mul(a, b)])]),
 "N18 isothermal work": (lambda n, V: 2.6 * n * l(V), [A, W], [(0, [mul(ln(b), a)])]),
 "N19 log of a sum": (lambda u, v: 1.9 * l(u + v), [A, A], [(0, [ln(add(a, b))])]),
 "N20 phase difference": (lambda u, v: 1.7 * np.cos(u - v), [T, T], [(0, [cs(sub(a, b))])]),
 "N21 exponential decay": (lambda N, t: 1.2 * N * e(-.73 * t), [W, P], [(1, [ln(a), b])]),
 "N22 force component": (lambda m, t: 9.3 * m * s(t), [A, A], [(0, [mul(sn(b), a)])]),
 "N23 Gaussian 2D": (lambda u, v: 3.9 * e(-.31 * u ** 2 - .17 * v ** 2), [A, A], [(1, [sq(a), sq(b)])]),
 "N24 linear + quadratic": (lambda u, v: 1.1 + 2.3 * u - .84 * v ** 2, [A, A], [(0, [a, sq(b)])]),
 "N25 parallel resistors": (lambda u, v: u * v / (u + v), [W, W], [(0, [inv(add(inv(a), inv(b)))]), (0, [div(mul(a, b), add(a, b))])]),
 "N26 growth on one substrate": (lambda S, X: 1.4 * S * X / (.9 + S), [P, W], [(0, [mul(b, div(a, sh(a)))]), (0, [div(b, sh(inv(a)))])]),
 "N27 travelling wave": (lambda u, t: 2.2 * s(1.8 * u - 1.3 * t), [A, A], [(0, [sn(add(sc(a), sc(b)))])]),
 "N28 Breit-Wigner": (lambda E, M: 1.5 / ((E ** 2 - M ** 2) ** 2 + M ** 2), [A, A], [(0, [inv(add(sq(sub(sq(a), sq(b))), sq(b)))])]),
 "N29 v0 + a t": (lambda v, g, t: 1.3 * v + .9 * g * t, [W, A, A], [(0, [mul(b, c), a])]),
 "N30 discharge": (lambda V, k, t: 1.1 * V * e(-.38 * k * t), [W, A, A], [(1, [ln(a), mul(b, c)])]),
 "N31 Newton cooling": (lambda h, u, v: .86 * h * (u - v), [A, W, W], [(0, [mul(sub(b, c), a)])]),
 "N32 series circuit": (lambda V, r, R: 1.2 * V / (r + R), [W, A, A], [(0, [div(a, add(b, c))])]),
 "N33 standing wave": (lambda B, k, z: .95 * B * s(k * z), [W, A, A], [(0, [mul(sn(mul(b, c)), a)])]),
 "N34 Bernoulli": (lambda r, v, p: .5 * r * v ** 2 + 1.2 * p, [A, A, W], [(0, [mul(sq(b), a), c])]),
 "N35 Vmax S/(K + S)": (lambda V, S, K: 1.1 * V * S / (K + S), [W, P, A], [(0, [div(mul(a, b), add(b, c))]), (0, [mul(a, div(b, add(b, c)))])]),
 "N36 norm in 3D": (lambda u, v, w: 1.3 * q(u ** 2 + v ** 2 + w ** 2), [A] * 3, [(0, [sr(add(add(sq(a), sq(b)), sq(c)))])]),
 "N37 Shannon capacity": (lambda B, S, N: 1.44 * B * l(1 + S / N), [A, W, A], [(0, [mul(ln(sh(div(b, c), F(1))), a)])]),
 "N38 rotation": (lambda u, t, v: 1.2 * u * np.cos(t) - .9 * v * s(t), [W, T, W], [(0, [mul(cs(b), a), mul(sn(b), c)])]),
 "N39 two products": (lambda u, v, w, z: 1.4 * u * v - .8 * w * z, [A] * 4, [(0, [mul(a, b), mul(c, d)])]),
 "N40 heat conduction": (lambda k, u, v, L: 2.1 * k * (u - v) / L, [A, W, W, A], [(0, [div(mul(a, sub(b, c)), d)])])}
if __name__ == "__main__":
    import graph_eml as G, bench_classic as BC, rand_diag as D
    bt = lambda n, p: min(float(G.bits([G.canon(r) for r in R], p, G.SHARE)) + 2 * t + len(R) + 1 for t, R in D.truths([n], "law")); X = np.random.default_rng(0); out = {}
    U = {n: X.uniform(*np.array(v[1], float).T, (2000, len(v[1]))) for n, v in NEW.items()}; res = lambda M, y: np.abs(M @ np.linalg.lstsq(M, y, rcond=None)[0] - y).max() / np.abs(y).max()
    for n, (f, box, E) in NEW.items():
        M = G.Model(U[n], f(*U[n].T)); assert all(D.exact(M, t, tuple(sorted(map(G.canon, R), key=repr)))[0] < 1e-6 for t, R in E), n
        Z = X.uniform(1.1, 1.9, (200, len(box))); y = f(*Z.T); assert not [k for k, (_, g, b2) in BC.T.items() if len(b2) == len(box) and res(np.c_[np.ones(200), np.nan_to_num(g(*Z.T))], y) < 1e-6], n
    for nm, L in (("classic", {n: len(v[2]) for n, v in BC.T.items()}), ("new", {n: len(v[1]) for n, v in NEW.items()})):
        B = {n: bt(n, p) for n, p in L.items()}; print(nm, "all", np.quantile(list(B.values()), [0, .25, .5, .75, 1]).round(1), "| mean", np.mean(list(B.values())).round(1), "|", {p: (sum(v == p for v in L.values()), round(float(np.mean([B[n] for n in L if L[n] == p])), 1)) for p in (1, 2, 3, 4)})
        if nm == "new": print({n[:3]: round(v, 1) for n, v in B.items()})
