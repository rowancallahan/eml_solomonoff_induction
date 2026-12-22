"""Checks of core_poly.py: every expression below is scored as it should be; data are reproducible."""
import numpy as np, sympy as sp, core_poly as C
rng = np.random.default_rng(0); X = rng.uniform(.5, 3, (2000, 4)); xs = sp.symbols("x1:5", positive=True); S = lambda s: sp.sympify(s, locals={str(x): x for x in xs})
def exact(s, M, f):
    e, T = S(s), {frozenset(m.items()) for m in M}; m = C.expand(e, xs, X, f); return (m is not None and set(m) == T) or C.refit(e, xs, X, f, len(T))[0]
a, b, c, d = X.T; P = [{0: 1, 1: 1}]; f = 1 + 1.7 * a * b
assert exact("1.1 + 1.69*x1*x2", P, f) and exact("exp(.5 + 1.01*log(x1) + .98*log(x2)) + .9", P, f) and exact("x1*x2/0.6 + 1.02", P, f)
assert not exact("1.1 + 1.7*(x1+0.01)*(x2-0.02)", P, f) and not exact("1.7*x1*x2 + 0.01*x3", P, f) and not exact("1.7*x1*x2*(1+0.001*x1)", P, f) and not exact("1.7*x1*x2*x3**0.01", P, f) and not exact("1.7*x1", P, f)
M = [{0: 1}, {0: 2}, {1: 1}, {0: 1, 1: 1}]; f = 2 + a + .5 * a * a - b + .3 * a * b
assert exact("(x1 + 1.1)**2*0.49 + x2*(0.31*x1 - 1.02)", M, f) and not exact("x1 + x1**2 - x2", M, f)
M = [{0: 1, 1: 1, 2: -2}, {3: 1}]; f = a * b / c ** 2 + d
assert exact("x1*x2/x3**2*1.02 + 0.99*x4", M, f) and exact("(x1*x2*1.01 + x4*x3**2)/x3**2", M, f) and not exact("x1*x2/(x3**2 + 0.01) + x4", M, f) and exact("exp(log(x1)+log(x2)-2.03*log(x3)) + x4", M, f)
for s in (720000, 720040, 720107): A, B = C.data(s), C.data(s); assert (A["y"] == B["y"]).all() and np.allclose(A["ft"], A["a"] + sum(k * C.col(m, A["Xt"]) for k, m in zip(A["c"], A["M"])))
print("ok")

# ---------------- group code: Kraft sum by enumeration of every set of monomials; canonical trees; fast prior = exact prior
import itertools, graph_eml as G; G.GROUP = True
from math import exp
monos = lambda p, D: [tuple((j, c.count(j)) for j in sorted(set(c))) for g in range(1, D + 1) for c in itertools.combinations_with_replacement(range(p), g)]
for p, D in ((1, 4), (2, 4), (3, 2)):
    A = monos(p, D); assert len({G.mtree(m) for m in A}) == len(A) and all(G.mono(G.mtree(m)) == m and G.norm(G.mtree(m)) == G.mtree(m) for m in A)
    t = sum(exp(G.glp(p, len(V), k)) for b in itertools.product((0, 1), repeat=len(A)) for V, k in [G.gstat([m for m, x in zip(A, b) if x])]); print(f"Kraft sum p={p} D={D}: {t:.4f}"); assert t <= 1
D = C.data(720019); m = G.Model(D["X"], D["y"], D["noise"]); m.build(); base = m.lprior(0, ()) - m.pri(())[0]; n = 0; mon = np.flatnonzero(m.pdeg > 0)
for i in range(60):
    tr = tuple(sorted((m.pt[j] for j in rng.choice(mon if i % 2 else len(m.pt), rng.integers(0, 6), replace=False)), key=repr)); P0, P1 = m.pri(tr); own = abs(G.bits(tr, m.p) - sum(G.bits([e], m.p) for e in tr)) < 1e-9; assert not own or abs(m.lprior(0, tr) - P0 - base) < 1e-8
    for j in rng.choice(len(m.pt), 20):
        new = (*tr, m.pt[j]); plain = abs(G.bits(new, m.p) - sum(G.bits([e], m.p) for e in new)) < 1e-9  # no shared subtree (pointers are only in the exact prior)
        if m.pt[j] not in tr and plain: assert abs(m.lprior(0, tuple(sorted(new, key=repr))) - P1[j] - base) < 1e-8; n += 1
assert n > 300; print("fast prior = exact prior,", n, "additions")
