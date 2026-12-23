"""NOT USED, FAILED: 4 settings on the missed N = 50 linreg sets (first setting 4 sets, the others 6) solved 1 of 22 cases, and the restarts agreed on the wrong state.
Restarts over the constant-free additive states: roots from ALL x_j, u(x_j), x_i x_j, x_i / x_j.  Search only: the scores and the prior are those of model.py.
Such a state is a linear regression, so its log posterior is closed form, and the full conditional of one root given the others is one pass over the dictionary (three matrix products, whatever the number of roots).
One restart walks the number of roots K up from the empty state: add a root drawn from its full conditional among states of size K + 1 (there is no option 'no root', so it crosses sizes that do not pay yet), then redraw a few
roots the same way; it ends when size no longer pays by GAP nats, then drops roots while that pays.  Restarts are independent; they end when the last AGREE of them end at the same best state, or at t_end."""
import time, numpy as np, model
from math import lgamma, log
from scipy.special import gammaln
LN2, GAP, REDRAW, AGREE = np.log(2), 15., 3, 3
class Wide:
    def __init__(s, m):
        assert m.noise in ("normal", "lognormal"); X = m.X; s.m, s.N, s.p = m, *X.shape; s.top = int(m.noise == "lognormal")  # both are linear on m.z
        E = [("x", j) for j in range(s.p)] + [(u, ("x", j)) for u in model.U if u != "neg" for j in range(s.p)]
        with np.errstate(all="ignore"): F = np.array([model.ev(e, X, None) for e in E]); ok = np.isfinite(F).all(1) & (np.abs(F).max(1) < 1e9) & (F.std(1) > 1e-9 * (1 + np.abs(F).max(1)))
        F = F[ok]; F = F - F.mean(1)[:, None]; s.E, s.F = [e for e, o in zip(E, ok) if o], (F / np.linalg.norm(F, axis=1)[:, None]).astype(np.float32); n1 = len(s.E)
        s.X = (X / np.sqrt((X ** 2).mean(0))).astype(np.float32); s.R = [s.X] + [1 / s.X] * bool(np.abs(X).min() > 1e-3 * np.abs(X).max())  # right factors of the pairs; ratios only if every input stays away from 0
        price = lambda e: model.bits([e], s.p); bm = price(("mul", ("x", 0), ("x", 1))) if s.p > 1 else 0; bd = price(("div", ("x", 0), ("x", 1))) if s.p > 1 else 0; pp = s.p * s.p
        s.off = np.array([n1, n1 + pp]); s.b = np.concatenate([[price(e) for e in s.E], np.where(np.tri(s.p, dtype=bool), np.inf, bm).ravel()] + [np.where(np.eye(s.p, dtype=bool), np.inf, bd).ravel()] * (len(s.R) - 1)).astype(np.float32)
        nn = lambda A: (s.X ** 2).T @ (A ** 2) - (s.X.T @ A) ** 2 / s.N
        s.n2 = np.concatenate([np.ones(n1, np.float32)] + [nn(A).ravel() for A in s.R]); s.n2 = np.maximum(s.n2, 1e-12); s.z = m.z - m.z.mean()
    def dot(s, v):  # every dictionary column (centred) . v, v orthogonal to 1
        v = v.astype(np.float32); A = (s.X * v[:, None]).T; return np.concatenate([s.F @ v] + [(A @ B).ravel() for B in s.R])
    def tree(s, i):
        if i < s.off[0]: return s.E[i]
        a, b = divmod(int(i - s.off[0]) % s.p ** 2, s.p); return model.canon(("mul" if i < s.off[1] else "div", ("x", a), ("x", b)))
    def col(s, i): v = model.ev(s.tree(i), s.m.X, None); v = v - v.mean(); return v / np.linalg.norm(v)
    def lp(s, rss, K, b): return s.m.lev(rss, K) + lgamma(K + 1) - LN2 * (K + 1 + 2 * s.top + np.log2(1.25) + b)
    def fit(s, S):  # residual, orthonormal basis of the columns, log posterior
        Q = np.linalg.qr(np.array([s.C[i] for i in S]).T)[0] if S else np.zeros((s.N, 0)); r = s.z - Q @ (Q.T @ s.z); r = r - Q @ (Q.T @ r); return r, Q, s.lp(r @ r, len(S), float(s.b[S].sum()))
    def draw(s, S, r, d):  # a further root from its full conditional; d = squared norm of every column given S
        g = s.dot(r) ** 2 / np.where(d > 1e-4 * s.n2, d, np.inf); K = len(S) + 1; l = -(s.N - 1) / 2 * np.log1p(s.N * np.maximum(r @ r - g, 1e-9 * s.m.zz) / s.m.zz) - LN2 * s.b; l[S] = -np.inf
        w = np.cumsum(np.exp((l - l.max()).astype(float))); i = int(np.searchsorted(w, s.rng.random() * w[-1], side="right")); assert np.isfinite(l[i]); s.C.setdefault(i, None); s.C[i] = s.col(i); return i
    def without(s, S, k):  # drop root k: its unit residual given the others
        T = S[:k] + S[k + 1:]; r, Q, l = s.fit(T); u = s.C[S[k]]; u = u - Q @ (Q.T @ u); return T, r, u / np.linalg.norm(u), l
    def restart(s, rng):
        s.rng, s.C = rng, {}; S, d = [], s.n2.copy(); r, _, l = s.fit(S); best = (l, S)
        def join(S, r, d):  # add one root
            i = s.draw(S, r, d); _, Q, _ = s.fit(S); u = s.C[i] - Q @ (Q.T @ s.C[i]); u /= np.linalg.norm(u); d = d - s.dot(u) ** 2; S = S + [i]; r, _, l = s.fit(S); return S, r, d, l
        while len(S) < s.N // 4 and time.time() < s.m.t_end:
            S, r, d, l = join(S, r, d); top = l
            for k in rng.permutation(len(S))[:REDRAW] if len(S) > 1 else ():
                T, r, u, _ = s.without(S, int(k)); S, r, d, l = join(T, r, d + s.dot(u) ** 2); top = max(top, l)
                if l > best[0]: best = l, S
            if l > best[0]: best = l, S
            if top < best[0] - GAP and len(S) > len(best[1]) + 1: break
        l, S = best
        while S and (q := max((s.without(S, k)[3], k) for k in range(len(S))))[0] > l: l, S = q[0], S[:q[1]] + S[q[1] + 1:]
        return l, tuple(sorted(S))
def wide(m, seed, frac=.6):
    """Independent restarts, then the best state scored by the model.  -> that state, number of restarts, whether they agreed"""
    W = Wide(m); t1 = time.time() + frac * (m.t_end - time.time()); R = []
    while time.time() < t1:
        R.append(W.restart(np.random.default_rng((seed, 77, len(R))))); b = max(R)
        if len(R) >= AGREE and all(q[1] == b[1] for q in R[-AGREE:]): break
    S = sorted(set(R), reverse=True)[:5]; st = [m.state(W.top, [(W.tree(i), ()) for i in S_]) for _, S_ in S]; m.wide = R
    return max(st, key=lambda x: x.lp), len(R), len(R) >= AGREE and len({q[1] for q in R[-AGREE:]}) == 1
