"""Part 2b: reference.py and sampler.py against my own integrals and my own Metropolis matrix, from the definitions on the page.  Seeds 7400200-7400219."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, itertools, math, numpy as np
from types import SimpleNamespace
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import reference as R, sampler as S, model as M
lse = lambda a: a.max() + math.log(np.exp(a - a.max()).sum()); lg = math.lgamma
def null(y): n = len(y); return lg((n - 1) / 2) - (n - 1) / 2 * math.log(math.pi * ((y - y.mean()) ** 2).sum()) - math.log(n) / 2
def constant(u, op, x, y):  # b (g = N), intercept, sigma in closed form; c on a plain grid in the angle of the Cauchy(0, 5 unit)
    n = len(y); k = 400000; t = (np.arange(k) + .5) / k * math.pi - math.pi / 2; c = 5 * np.tan(t) * (1 / np.ptp(x) if op == "sc" else np.abs(x).mean()); yc = y - y.mean(); tss = yc @ yc; l = np.full(k, -np.inf)
    for s in range(0, k, 20000):
        a = c[s:s + 20000, None] * x if op == "sc" else c[s:s + 20000, None] + x
        with np.errstate(all="ignore"): F = {"exp": lambda: np.exp(a - a.max(1)[:, None]), "sin": lambda: np.sin(a), "ln": lambda: np.log(a), "sq": lambda: a * a, "sqrt": lambda: np.sqrt(a)}[u]()
        ok = np.isfinite(F).all(1); F = np.where(ok[:, None], F, 0); F = F - F.mean(1)[:, None]; ff = (F * F).sum(1); r2 = np.where(ff > 1e-20, (F @ yc) ** 2 / np.where(ff > 1e-20, ff, 1), 0) / tss
        l[s:s + 20000] = np.where(ok, (n - 2) / 2 * math.log1p(n) - (n - 1) / 2 * np.log1p(n * np.clip(1 - r2, 0, 1)), -np.inf)
    return lse(l) - math.log(k)
def expo(z, y):  # exp output, one term: flat m = exp(level at the centre), b ~ N(0, N s2 / m^2 / z'z), d(s2) / s2 in closed form; m, b on a grid
    n = len(y); z = z - z.mean(); zz = z @ z; M_ = np.linspace(1e-3, 3 * np.abs(y).max(), 1500); b = np.linspace(-6, 6, 4001) / np.ptp(z); E = np.exp(b[:, None] * z); A = (E * E).sum(1) + b * b * zz / n; q = y @ y - 2 * M_[:, None] * (E @ y) + M_[:, None] ** 2 * A
    return lse((lg((n + 1) / 2) - (n + 1) / 2 * np.log(math.pi * q) + np.log(M_)[:, None] + math.log(zz / n) / 2).ravel()) + math.log((M_[1] - M_[0]) * (b[1] - b[0])) - null(y)
x0 = ("x", 0); print("| equation | reference.py | mine | difference |\n|---|---|---|---|")
for i, (u, op) in enumerate((("exp", "sc"), ("sin", "sc"), ("ln", "sh"), ("sq", "sh"), ("sqrt", "sh"), ("sin", "sh"))):
    r = np.random.default_rng(7400200 + i); x = r.uniform(.5, 3, 30); y = np.sin(1.7 * x) + .3 * x + .3 * r.normal(size=30); a, b = R.exact(0, ((u, (op, x0)),), x[:, None], y, 1, {}), constant(u, op, x, y); print("| %s(%s) | %.4f | %.4f | %.1e |" % (u, "c x" if op == "sc" else "x + c", a, b, a - b))
for i, (s, e) in enumerate(((.5, .3), (1., .1), (.1, .5), (-.8, 1.))):
    r = np.random.default_rng(7400210 + i); x = r.uniform(.5, 3, 30); y = np.exp(.3 + s * x) + e * r.normal(size=30); a, b = R.exact(1, (x0,), x[:, None], y, 1, {}), expo(x, y); print("| exp(a + b x), b = %g | %.4f | %.4f | %.1e |" % (s, a, b, a - b))
r = np.random.default_rng(7400219); T = [("x", j) for j in range(3)] + [("ln", ("x", 0)), ("sin", ("sc", x0)), ("sq", ("sh", x0))]; s = SimpleNamespace(T=sorted(T, key=repr)); s.at = {t: i for i, t in enumerate(s.T)}
s.S = [(top, c) for k in range(4) for c in itertools.combinations_with_replacement(range(6), k) if all(c.count(j) == 1 or M.nth(s.T[j]) for j in c) for top in (0, 1) if k or not top]; s.G = [(t, tuple(s.T[j] for j in c)) for t, c in s.S]; s.ix = {g: i for i, g in enumerate(s.S)}
n = len(s.S); m = M.Model(r.uniform(1, 2, (20, 3)), r.normal(size=20) + 9); s.prior = np.array([m.lprior(*g) for g in s.G]); s.prior -= lse(s.prior); L = r.normal(0, 3, n); pi = np.exp(s.prior + L); pi /= pi.sum(); P, stay = S.matrix(s, s.prior + L)
p = np.exp(s.prior); J = p[None] * np.minimum(1, np.exp(L[None] - L[:, None])); J[np.arange(n), np.arange(n)] += 1 - J.sum(1); Q = .1 * J + .9 * (P.toarray() + np.diag(stay)); q = np.eye(n)[0]; d = 0
for k, w in S.law(s, P, stay, L, 0, 50): d = max(d, np.abs(w - q).max()); q = q @ Q
print("sampler, %d equations: pi P = pi to %.1e; law() against the full matrix, 50 steps: %.1e; distance to pi after 50 steps %.1e, after 2000 %.1e" % (n, np.abs(pi @ Q - pi).max(), d, np.abs(q - pi).sum() / 2, np.abs(np.linalg.matrix_power(Q, 2000)[0] - pi).sum() / 2))
