"""Part 2: blind.py against model.py, equation by equation.  python check/compare.py -> check/compare.json and a summary.  Own data, seeds 7400100 + i."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, itertools, math, numpy as np
from multiprocessing import Pool
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import blind as B, model as M
NAME = {"+": "add", "*": "mul", "/": "div", "square": "sq", "c*": "sc", "c+": "sh"}
tr = lambda e: e if e[0] == "x" else M.canon((NAME.get(e[0], e[0]), *map(tr, e[1:])))
TRUTH = {"plain": lambda X: 2 + X[:, 0] - .5 * X[:, -1], "exp": lambda X: np.exp(.2 + .8 * X[:, 0] - .3 * X[:, -1]), "const": lambda X: 1 + 2 * X[:, 0] / (1.5 + X[:, 0])}
CFG = list(itertools.product((1, 2, 5), (20, 60, 200), ("normal", "lognormal", "poisson"), TRUTH))
page = dict(B.BITS)
prog = {k: M.PRIOR["bits"][NAME.get(k, k)] for k in B.F} | {"x": M.PRIOR["bits"]["x"], "ptr": M.PRIOR["bits"]["pointer"], "c": M.PRIOR["bits"]["sc"] + M.CF}
def prior(t, top, p, table):
    B.BITS.update(table); B.W0 = 2 ** -table["x"]; return B.lprior(t, top, p)
def job(i):
    p, n, noise, truth = CFG[i]; r = np.random.default_rng(7400100 + i); X = r.uniform(.5, 3, (n, p)); f = TRUTH[truth](X)
    y = {"normal": lambda: f + .2 * r.normal(size=n), "lognormal": lambda: f * np.exp(.2 * r.normal(size=n)), "poisson": lambda: r.poisson(3 * f) * 1.}[noise]()
    if noise != "poisson": assert y.min() > 0
    B.BITS.update(page); pool = B.terms(X, depth=2 if p == 1 else 1, consts=p < 5, most=22)
    c = [e for e in pool if B.nfree(e)]; pool = [e for e in pool if not B.nfree(e)]; r.shuffle(c); r.shuffle(pool); pool = pool[:9] + c[:4]
    m = M.Model(X, y, noise); s0 = m.score(0, ()).lev; out = []
    for S in [q for K in (0, 1, 2) for q in itertools.combinations(pool, K)] + [(e, e) for e in c[:2]]:
        for top in (0, 1):
            st = m.score(top, tuple(map(tr, S))); mine = B.evidence(S, top, X, y, noise)
            out.append((i, str(S), int(top), len(S), sum(map(B.nfree, S)), prior(S, top, p, page), prior(S, top, p, prog), st.lpr, mine, st.lev - s0))
    return out
def absolute():  # the closed form against its definition: flat intercept, b ~ N(0, N s2 (Z'Z)^-1), d(s2) / s2; covariance written out, s2 by quadrature
    r = np.random.default_rng(7400099); w = 0
    for n, K in ((12, 0), (12, 1), (25, 3)):
        X = r.normal(size=(n, max(K, 1))); y = 1 + X[:, 0] + r.normal(size=n); H = np.linalg.qr(np.c_[np.ones(n), r.normal(size=(n, n - 1))])[0][:, 1:]
        Z = H.T @ X[:, :K]; C = np.eye(n - 1) + (n * Z @ np.linalg.solve(Z.T @ Z, Z.T) if K else 0); S = (H.T @ y) @ np.linalg.solve(C, H.T @ y); ld = np.linalg.slogdet(C)[1]
        u = np.linspace(-12, 12, 200001); l = -(n - 1) / 2 * (np.log(2 * np.pi) + u) - ld / 2 - S / 2 * np.exp(-u) - math.log(n) / 2
        w = max(w, abs(l.max() + math.log(np.exp(l - l.max()).sum() * (u[1] - u[0])) - M.Model(X, y).score(0, tuple(("x", j) for j in range(K))).lev))
    return w
if __name__ == "__main__":
    print("closed form against its definition, largest difference in nats: %.1e (sigma has the prior d(s^2)/s^2)" % absolute())
    with Pool(4) as P: R = [q for o in P.imap_unordered(job, range(len(CFG)), 1) for q in o]
    json.dump(R, open(os.path.dirname(os.path.abspath(__file__)) + "/compare.json", "w"))
    print(len(CFG), "data sets,", len(R), "equations")
    A = np.array([q[4:] for q in R], float); top = np.array([q[2] for q in R]); K = np.array([q[3] for q in R]); nz = np.array([CFG[q[0]][2] for q in R]); C = A[:, 0] > 0
    for name, col in (("page alone", 1), ("prices of the code", 2)):
        for lab, s in (("no constant", ~C), ("with constant", C)):
            d = np.abs(A[s, 3] - A[s, col]); print("prior, %s, %s: %d equations, within .05 nats %d, within 1e-9 %d, largest %.3f" % (name, lab, s.sum(), (d < .05).sum(), (d < 1e-9).sum(), d.max()))
    print("| noise | output | constant | equations | both refuse | only program refuses | only blind refuses | within .01 | program lower by > .01 | lower by > 1 | higher by > .01 | higher by > 1 | largest - / + |\n" + "|---" * 13 + "|")
    for noise in ("normal", "lognormal", "poisson"):
        for t in (0, 1):
            for c in (0, 1):
                s = (nz == noise) & (top == t) & (C == c); a, b = A[s, 4], A[s, 5]; f, g = np.isfinite(a), np.isfinite(b); d = (b - a)[f & g]
                print("|", " | ".join(map(str, (noise, "exp" if t else "linear", "yes" if c else "no", s.sum(), (~f & ~g).sum(), (f & ~g).sum(), (~f & g).sum(), (np.abs(d) <= .01).sum(), (d < -.01).sum(), (d < -1).sum(), (d > .01).sum(), (d > 1).sum(), "%.2f / %.2f" % (d.min(), d.max())))), "|")
