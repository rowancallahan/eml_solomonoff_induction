"""Part 4: written from page one of notes/theory_pure.md (theory-pure, bba2ebac).  Plain terms only, EVERY subset of p inputs, so no search and no sampler error.  numpy only.
python check/pure_blind.py            the page's own numbers
python check/pure_blind.py run        the simulation of check/part4_marks.md -> check/part4.jsonl;  seeds 7420000 + ..."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, itertools, math, numpy as np
from multiprocessing import Pool
R = np.array([.1, .3, 1, 3, 10, 30]); lg = math.lgamma; lC = lambda p, k: lg(p + 1) - lg(k + 1) - lg(p - k + 1); l2 = math.log(2)
unknown = lambda K, p: -2 * math.log(K + 1) - math.log(K + 2) - lC(p, K)                         # all terms plain: k = K
few = lambda K, p: -(2 * K + 1) * l2 - lC(p, K)
today = lambda K, p: -(2 * K + 1) * l2 + lg(K + 1) - K * math.log(p)                             # theory.md: K! / p^K
linear = lambda K, p: math.log((p + 2) / (p + 1)) - math.log((K + 1) * (K + 2)) - lC(p, K)       # settings table: linear_only
def subsets(p): return [np.array(list(itertools.combinations(range(p), K)), int).reshape(math.comb(p, K), K) for K in range(p + 1)]
def scores(X, y, S, coef):
    """per subset: log evidence against no term, posterior mean of the coefficients on standardised inputs.  coef "page": b ~ N(0, tau s^2), tau = min(1, r / K), mean over r; "g": g-prior, g = N"""
    n, p = X.shape; Z = (X - X.mean(0)) / X.std(0); yc = y - y.mean(); tss = yc @ yc; G = Z.T @ Z; c = Z.T @ yc; L, B = [], []
    for K, s in enumerate(S):
        if K == 0: L.append(np.zeros(1)); B.append(np.zeros((1, p))); continue
        A, v = G[s[:, :, None], s[:, None, :]], c[s]; b = np.zeros((len(s), p)); I = np.arange(len(s))[:, None]
        if coef == "g":
            if K > n - 2: L.append(np.full(len(s), -np.inf)); B.append(b); continue
            u = np.linalg.solve(A, v[:, :, None])[:, :, 0]; r = np.maximum(1 - (u * v).sum(1) / tss, 0); L.append((n - 1 - K) / 2 * math.log1p(n) - (n - 1) / 2 * np.log1p(n * r)); b[I, s] = u; B.append(b); continue
        e, Q = np.linalg.eigh(A); e = np.maximum(e, 0); q = (Q * v[:, :, None]).sum(1); t = np.minimum(1, R / K)[:, None, None]; d = 1 + t * e
        l = -np.log(d).sum(2) / 2 - (n - 1) / 2 * np.log(1 - (t * q * q / d).sum(2) / tss); m = l.max(0); w = np.exp(l - m); L.append(m + np.log(w.mean(0))); w /= w.sum(0)
        b[I, s] = (Q * (w[:, :, None] * t * q / d).sum(0)[:, None, :]).sum(2); B.append(b)
    return np.concatenate(L), np.concatenate(B)
def folds(n, r): k = min(10, n); return r.permutation(np.arange(n) % k), k
def ridge(X, y, lams):
    m, s = X.mean(0), X.std(0) + 1e-12; U, d, V = np.linalg.svd((X - m) / s, full_matrices=False); q = U.T @ (y - y.mean()); return [((V.T * (d / (d * d + l * len(y)))) @ q) / s for l in lams]
def lasso(X, y, lams):
    m, s = X.mean(0), X.std(0) + 1e-12; Z = (X - m) / s; n = len(y); G = Z.T @ Z / n; c = Z.T @ (y - y.mean()) / n; b = np.zeros(X.shape[1]); out = []
    for l in lams:
        for _ in range(2000):
            o = b.copy()
            for j in range(len(b)): g = c[j] - G[j] @ b + G[j, j] * b[j]; b[j] = np.sign(g) * max(abs(g) - l, 0) / G[j, j]
            if np.abs(b - o).max() < 1e-6 * (1 + np.abs(b).max()): break
        out.append(b / s)
    return out
def cv(f, X, y, lams, r):
    F, k = folds(len(y), r); e = np.zeros(len(lams))
    for j in range(k): a = F != j; e += [((y[~a] - y[a].mean() - (X[~a] - X[a].mean(0)) @ b) ** 2).sum() for b in f(X[a], y[a], lams)]
    return f(X, y, lams)[int(e.argmin())]
P = 12; ROWS = (.5, 1, 2, 3, 10, 30, 100); SNR = (.3, 3, 100, 10000); RHO = (0, .7); TRUTH = ("sparse", "dense", "mixed"); SETS = 40
CELLS = list(itertools.product(TRUTH, ROWS, SNR, RHO))
def one(a):
    c, k = a; truth, rows, snr, rho = CELLS[c]; r = np.random.default_rng(7420000 + 100 * c + k); n = int(P * rows); C = rho ** np.abs(np.subtract.outer(range(P), range(P))) if rho else np.eye(P); X = r.normal(size=(n, P)) @ np.linalg.cholesky(C).T
    b = np.zeros(P); big = r.choice(P, 2, replace=False)
    if truth != "dense": b[big] = r.choice((-1, 1), 2) * r.uniform(.7, 1.3, 2)
    if truth != "sparse": sm = np.setdiff1d(range(P), big) if truth == "mixed" else np.arange(P); b[sm] = r.normal(size=len(sm)) * (.25 if truth == "mixed" else 1)
    b *= math.sqrt(snr / (b @ C @ b)); y = X @ b + r.normal(size=n); err = lambda h: float((h - b) @ C @ (h - b) / snr); sd = X.std(0); S = subsets(P); out = {}; K = np.concatenate([np.full(len(s), i) for i, s in enumerate(S)]); sets = [set(map(int, t)) for s in S for t in s]
    Lp, Bp = scores(X, y, S, "page"); Lg, Bg = scores(X, y, S, "g"); Ll = np.r_[Lg[:-1], Lp[-1]]; Bl = np.r_[Bg[:-1], Bp[-1:]]
    for name, L, B, pr in (("adaptive", Lp, Bp, unknown), ("today", Lg, Bg, today), ("linear_only", Ll, Bl, linear), ("uniform", Lp, Bp, lambda K, p: -math.log(p + 1) - lC(p, K))):
        l = L + np.array([pr(k_, P) for k_ in range(P + 1)])[K]; w = np.exp(l - l.max()); w /= w.sum(); i = int(l.argmax()); out[name] = dict(best=err(B[i] / sd), avg=err(w @ B / sd), k=int(K[i]), right=sets[i] == set(np.flatnonzero(b)), share=float(w.max()), sup=sorted(sets[i]))
    out["ridge"] = err(cv(ridge, X, y, np.geomspace(1e-6, 100, 50), r)); lm = np.abs((X - X.mean(0)).T @ (y - y.mean()) / sd).max() / n; out["lasso"] = err(cv(lasso, X, y, lm * np.geomspace(1, 1e-4, 40), r))
    return dict(truth=truth, rows=rows, snr=snr, rho=rho, k=k, **out)
if __name__ == "__main__" and len(sys.argv) == 1:
    for f, page in ((few, "1.0 9.6 17.3 24.3 37.2 65.0 146 201"), (unknown, "1.0 10.2 17.4 23.6 34.1 54.5 99.5 20.0")): print("page:", page, "| here:", *["%.1f" % (-f(k, 100) / l2) for k in (0, 1, 2, 3, 5, 10, 30, 100)])
    print("theorem 1, plain terms only, sum over all sets of 12 inputs: few %.4f unknown %.4f" % tuple(sum(math.comb(12, K) * math.exp(f(K, 12)) for K in range(13)) for f in (few, unknown)))
    print("theorem 4: smallest unknown / few %.4f (page 4/9)" % min(2 ** (2 * K + 1) / ((K + 1) ** 2 * (K + 2) * math.comb(K, k)) for K in range(300) for k in range(K + 1)))
    r = np.random.default_rng(7419999); X = r.normal(size=(9, 3)) @ r.normal(size=(3, 3)); y = X[:, 0] + r.normal(size=9); Z = (X - X.mean(0)) / X.std(0); H = np.linalg.qr(np.c_[np.ones(9), r.normal(size=(9, 8))])[0][:, 1:]; v = H.T @ y; E = []
    for t in np.minimum(1, R / 3): C = np.eye(8) + t * H.T @ Z @ Z.T @ H; u = np.linspace(-15, 15, 100001); a = lambda C: np.exp(-4 * u - np.linalg.slogdet(C)[1] / 2 - v @ np.linalg.solve(C, v) / 2 * np.exp(-u)).sum(); E.append(a(C) / a(np.eye(8)))
    print("evidence, integral over s written out %.8f, formula %.8f" % (math.log(np.mean(E)), scores(X, y, subsets(3), "page")[0][-1]))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import infer, model   # after the blind part: the state k = p of class Linear, which the page calls exact
    for n in (10, 30, 200): X = r.normal(size=(n, 5)) + 1; y = X @ np.ones(5) + r.normal(size=n); m = infer.Linear(X, y); a = next(iter(m.cache.values())).lev - m.score(0, ()).lev; print("Linear, k = p, %d rows: program %.6f, page %.6f" % (n, a, scores(X, y, subsets(5), "page")[0][-1]))
elif __name__ == "__main__":
    J = [(c, k) for c in range(len(CELLS)) for k in range(SETS)]
    with Pool(int(sys.argv[2])) as Q, open(os.path.dirname(os.path.abspath(__file__)) + "/part4.jsonl", "w") as f:
        for d in Q.imap_unordered(one, J, 8): f.write(json.dumps(d) + "\n")
