"""Independent program, written from notes/theory.md alone (commit e862dda). numpy only; nothing imported from the repository.
Every equation of a small space: prior, evidence, posterior.  G# = gap of the text, see check/gaps.md.
Tree: ("x", j) | (name, child) | (name, left, right) | ("c*", child) | ("c+", child), the last two hold one free constant."""
import itertools, math
import numpy as np
np.seterr(all="ignore")
SHIFT = 2.12                                    # "2.12 bits per symbol": printed prices are half-integers + 2.12 (G2)
BITS = {k: v + SHIFT for k, v in {"+": 2, "*": 2, "exp": 2, "ln": 2, "square": 2.5, "/": 2.5, "sqrt": 3, "sin": 3.5,
        "cos": 3.5, "neg": 4, "cube": 4}.items()}
W0 = 1 - .5 / .565                              # from v = (w - W0) / (1 - W0) = .435 at w = .5
BITS["x"] = -math.log2(W0)                      # G1: price of x is not printed; W0 taken as its share
BITS["ptr"] = 3 + SHIFT                         # G1: guess
BITS["c"] = 3 + SHIFT + math.log2(4 / 3)        # G1: guess for the word "constant", free share 3/4
W, STOP, ROOT, EXPOUT = .5, .5, .5, .2
F = {"exp": np.exp, "ln": np.log, "square": np.square, "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "neg": np.negative,
     "cube": lambda t: t ** 3, "+": np.add, "*": np.multiply, "/": np.divide}
COM = ("+", "*")
kids = lambda e: () if e[0] == "x" else e[1:]
nfree = lambda e: (e[0] in ("c*", "c+")) + sum(map(nfree, kids(e)))

def val(e, X, c):                               # c: iterator over the constants, in writing order
    if e[0] == "x": return X[:, e[1]]
    if e[0] == "c*": k = next(c); return k * val(e[1], X, c)
    if e[0] == "c+": k = next(c); return k + val(e[1], X, c)
    return F[e[0]](*[val(k, X, c) for k in kids(e)])

def bits(trees, p, nest=0):
    """code of the roots in this order; repeated OPERATOR parts by pointer if shorter (G3: may an input be pointed to?)"""
    seen = []
    def b(e, inside):
        if e[0] == "x": return BITS["x"] + math.log2(p)
        op = e[0] not in ("c*", "c+")                # part 1 had startswith("c"): cos and cube were priced as constants (own error, found in part 2)
        ptr = BITS["ptr"] + math.log2(len(seen)) if e in seen else math.inf
        if ptr < math.inf: return ptr + nest * inside
        seen.append(e)
        return BITS[e[0] if op else "c"] + (nest * inside if op else 0) + sum(b(k, inside or op) for k in kids(e))
    return sum((math.log2(p) - math.log2(W)) if t[0] == "x" else b(t, False) + math.log2((1 - W0) / (1 - W)) for t in trees)

def lprior(trees, top, p, nest=0):              # natural log of 2^-L, K! orders added
    K = len(trees)
    return math.log(STOP) + K * math.log(ROOT) + math.lgamma(K + 1) + math.log(EXPOUT if top else 1 - EXPOUT) - math.log(2) * bits(sorted(trees), p, nest)

def deviance(y, m, noise):
    if noise == "poisson": return 2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - y + m) if (m > 0).all() else np.inf
    r = np.sum((y - m) ** 2)
    return r if np.isfinite(r) else np.inf

def fit(trees, top, X, y, noise, starts=(1., .3, 3., -1.)):
    """smallest misfit over a, b, c. Family lognormal: ln y normal around ln(mean) (G5)."""
    n, K, C = len(y), len(trees), sum(map(nfree, trees))
    t = np.log(y) if noise == "lognormal" else y
    out = {(0, 0): "id", (1, 0): "exp", (0, 1): "ln", (1, 1): "id"}[int(top), int(noise == "lognormal")]
    def design(c):
        it = iter(c); return np.column_stack([np.ones(n)] + [val(e, X, it) for e in trees])
    def mean(D, b):
        eta = D @ b
        return (eta, np.ones(n)) if out == "id" else (np.exp(eta),) * 2 if out == "exp" else (np.log(eta), 1 / eta)
    best = np.inf
    for s in starts if C else (1.,):
        c = np.full(C, s); D = design(c)
        if not np.isfinite(D).all(): continue
        if C == 0 and out == "id" and noise != "poisson":
            return deviance(t, D @ np.linalg.lstsq(D, t, rcond=None)[0], noise)
        goal = np.log(np.maximum(y, y[y > 0].min() / 2)) if out == "exp" else y          # start: linear fit of the inverse
        b = np.linalg.lstsq(D, goal, rcond=None)[0]
        if not np.isfinite(deviance(t, mean(D, b)[0], noise)): b = np.r_[np.log(y.mean()) if out == "exp" else y.mean(), np.zeros(K)]
        th, dev, lam = np.r_[b, c], deviance(t, mean(D, b)[0], noise), 1e-3
        for _ in range(300):
            D = design(th[K + 1:]); m, g = mean(D, th[:K + 1]); J = np.zeros((n, K + 1 + C)); J[:, :K + 1] = D * g[:, None]
            for i in range(C):
                h = np.zeros(C); h[i] = 1e-6 * (1 + abs(th[K + 1 + i]))
                J[:, K + 1 + i] = (mean(design(th[K + 1:] + h), th[:K + 1])[0] - mean(design(th[K + 1:] - h), th[:K + 1])[0]) / (2 * h[i])
            if not np.isfinite(J).all(): break
            w = 1 / np.sqrt(np.maximum(m, 1e-12)) if noise == "poisson" else np.ones(n)
            A, r = J * w[:, None], (t - m) * w; sc = np.sqrt((A ** 2).sum(0)) + 1e-300; A = A / sc; done = True
            while lam < 1e12:
                new = th + np.linalg.solve(A.T @ A + lam * np.eye(len(th)), A.T @ r) / sc
                Dn = design(new[K + 1:]); d = deviance(t, mean(Dn, new[:K + 1])[0], noise) if np.isfinite(Dn).all() else np.inf
                if d < dev: done = dev - d < 1e-11 * dev; th, dev, lam = new, d, lam / 10; break
                lam *= 10
            if done: break
            lam = max(lam, 1e-12)
        best = min(best, dev)
    return best

def evidence(trees, top, X, y, noise="normal"):
    """log p(y | G) - log p(y | no term). d = terms + free constants. normal, lognormal: g-prior with g = N; Poisson: BIC."""
    n, d = len(y), len(trees) + sum(map(nfree, trees))
    t = np.log(y) if noise == "lognormal" else y
    tss = deviance(t, np.full(n, t.mean()), noise)
    if not trees: return 0.
    rss = fit(trees, top, X, y, noise)
    if noise == "poisson": return (tss - rss) / 2 - d / 2 * math.log(n)
    return (n - 1 - d) / 2 * math.log1p(n) - (n - 1) / 2 * math.log1p(n * rss / tss)

def terms(X, names=tuple(F), depth=2, consts=False, most=99.):
    """all trees up to `depth` operators deep and `most` bits, one (the shortest) per class a + b t (G4: classes decided on the data)"""
    p = X.shape[1]; level = [("x", j) for j in range(p)]; allt = list(level)
    for _ in range(depth):
        wrap = lambda e: [e] + ([("c*", e), ("c+", e)] if consts and nfree(e) == 0 else [])
        new = [(f, k) for f in names if f not in ("+", "*", "/") for e in allt for k in wrap(e)]
        new += [(f, a, b) for f in names if f in ("+", "*", "/") for a in allt for b in allt if f not in COM or a <= b]
        allt = list(dict.fromkeys(allt + [e for e in new if bits([e], p) <= most]))
    best = {}
    for e in sorted(allt, key=lambda e: (bits([e], p), str(e))):
        vs = [val(e, X, iter([c] * nfree(e))) for c in ((.7, 1.9) if nfree(e) else (1.,))]
        if not all(np.isfinite(v).all() and v.std() > 1e-9 * (1 + abs(v.mean())) for v in vs): continue
        z = np.concatenate([(v - v.mean()) / v.std() for v in vs]); z = z * np.sign(z[np.argmax(np.abs(z) > 1e-3)])
        best.setdefault((nfree(e), tuple(np.round(z[:12], 7))), e)
    return list(best.values())

def posterior(X, y, pool, kmax=2, noise="normal", tops=(False, True)):
    """[(trees, top, log prior, log evidence, share)], best first. The empty equation is counted once, linear output (G6)."""
    rows = []
    for K in range(kmax + 1):
        for S in itertools.combinations(sorted(pool), K):
            for top in tops if K else (False,):
                if top and not (y > 0).any(): continue
                ev = evidence(S, top, X, y, noise)
                if np.isfinite(ev): rows.append((S, top, lprior(S, top, X.shape[1]), ev))
    l = np.array([r[2] + r[3] for r in rows]); s = np.exp(l - l.max()); s /= s.sum()
    return [rows[i] + (s[i],) for i in np.argsort(-s)]

if __name__ == "__main__":
    x = [("x", j) for j in range(3)]; s, l, e = ("sin", x[0]), ("ln", x[1]), ("exp", x[2])
    pairs = [((s, ("ln", x[0])), (("sin", ("ln", x[0])),), 1), ((s, l), (("*", s, l),), 2), ((s, l, e), (("*", ("*", s, l), e),), 4)]
    for name, (sep, nested, m) in zip(("11.1 12.7 14.4 16.1", ".3 1.1 .3 1.1", ".1 .9 .1 .9"), pairs):      # table "smallest nest"
        got = [((lprior(nested, 0, p) - lprior(sep, 0, p)) + (len(sep) - 1) / 2 * math.log1p(n)) / math.log(2) / m for p in (10, 100) for n in (200, 2000)]
        print("nest table: page", name, "| here", *["%.1f" % g for g in got])
    print("root gap: page .66 bits, 79%% plain | here %.2f, %.2f" % (-math.log2(.435 + .565 * .35), (.435 + .565 * W0) / (.435 + .565 * .35)))
    r = np.random.default_rng(7400000); X = r.uniform(.5, 3, (60, 2)); y = 1 + X[:, 0] * X[:, 1] + r.normal(0, .5, 60)
    pool = terms(X, depth=1); post = posterior(X, y, pool); print(len(pool), "terms,", len(post), "equations")
    for t, top, lp, ev, sh in post[:5]: print("%.3f prior %.2f evidence %.2f exp=%d %s" % (sh, lp, ev, top, t))
    for noise in ("normal", "lognormal", "poisson"):
        z = {"normal": y, "lognormal": np.exp(X[:, 0] - .5 * X[:, 1] + r.normal(0, .2, 60)), "poisson": r.poisson(np.exp(X[:, 0])) * 1.}[noise]
        for eq in (((x[0],), 1), ((x[0],), 0), ((("ln", ("c+", x[0])),), 0), ((("exp", ("c*", x[0])),), 0)): print(noise, eq, "%.3f" % evidence(*eq, X, z, noise))
