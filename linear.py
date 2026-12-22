"""The linear part of a graph as ONE object: y = a + X_S b + Z u + e,  e ~ N(0, s2 I).   Exact posterior over (S, lam, tau) for the linear graphs.
  S: subset of the inputs, k = |S|. Every graph has exactly one linear part, so no token: k ~ Geometric(r) with r ~ U(0, 1) integrated out,
     P(k) = 1 / ((k + 1) (k + 2)) (renormalised to k <= p), then which subset, 1 / C(p, k). A fixed r = 1/2 costs 28 nats at k = 40, against 7.
  b ~ N(0, tau s2 I) on the standardised inputs Z, tau on the grid TAU (tau = 1: unit information; a fixed tau or g = N expects a signal / noise ratio that grows with k, which buries the truth at large k).
  u: optional dense background of many small effects, u ~ N(0, lam s2 I), integrated out: one switch (1 bit) and one variance on a grid of signal / noise ratios RHO.
  a, b, u, s2 are collapsed: with V = I + lam Z Z', everything is the lam = 0 formula on V^-1/2 (X, y), minus 1/2 log|V|.
Inference: sequential Monte Carlo over k. Answer: one linear equation a + X beta (posterior mean) and its support {inclusion probability > 3/4}; also the MAP S.
Sources: BSLMM (Zhou, Carbonetto, Stephens 2013), SMC on binary spaces (Schaefer, Chopin 2011), informed proposals (Zanella 2020)."""
import numpy as np
np.seterr(divide="ignore")  # log 0 = -inf: an impossible move
from scipy.special import gammaln
LN2, RHO, TAU = np.log(2), (.1, .3, 1., 3., 10., 30.), np.array([.01, .03, .1, .3, 1., 3., 10., 30.])
def ldense(p): return -2 * np.log(p + 1.)  # log mass of the dense term = the size rule at k = p, 1 / (p + 1)^2; the few-term sets share the rest
def logsumexp(x, axis=None):  # scipy.special.logsumexp without its overhead
    x = np.asarray(x); m = np.max(x, axis, keepdims=True); r = m + np.log(np.sum(np.exp(x - np.where(np.isfinite(m), m, 0.)), axis, keepdims=True)); return r.item() if axis is None else np.squeeze(r, axis)
def slab(G, xy, zz, N):  # THE scale rule, for every graph: b ~ N(0, tau s2 I) on standardised columns (squared norm N), a flat, 1 / s2: log evidence at each tau of TAU up to c(N); G = X'X, xy = X'y, zz = y'y (batches allowed)
    k = xy.shape[-1]; W = np.empty((*np.shape(zz), len(TAU), k + 1, k + 1)); W[..., :k, :k] = G[..., None, :, :]; W[..., k, :k] = W[..., :k, k] = xy[..., None, :]; W[..., k, k] = np.asarray(zz)[..., None]
    W[..., range(k), range(k)] += 1 / TAU[:, None]; d = 2 * np.log(np.diagonal(np.linalg.cholesky(W), axis1=-2, axis2=-1)); return -(N - 1) / 2 * d[..., k] - (k * np.log(TAU) + d[..., :k].sum(-1)) / 2  # last pivot^2 = zz - R
def lsub(k, p): return np.log(p + 2) - np.log(p + 1) - np.log((k + 1.) * (k + 2.)) - gammaln(p + 1) + gammaln(k + 1) + gammaln(p - k + 1)  # log prior of one subset of size k; sums to 1 over all 2^p
class Linear:
    def __init__(s, X, y):
        s.N, s.p = N, p = X.shape; s.seen = {}; s.mu, s.sd, s.ym = X.mean(0), X.std(0), y.mean(); s.sd = np.where(s.sd > 0, s.sd, 1.); Z, yc = (X - s.mu) / s.sd, y - s.ym
        d, Q = np.linalg.eigh(Z @ Z.T); ok = d > 1e-9 * d[-1]; d, Q = d[ok], Q[:, ok]; A, t = Q.T @ Z, Q.T @ yc; e0 = max(yc @ yc - t @ t, 0.); s.Q, s.d, s.t, s.yc = Q, d, t, yc; s.lam = np.r_[0., np.array(RHO) * (N - 1) / d.sum()]
        s.c = gammaln((N - 1) / 2) - (N - 1) / 2 * np.log(np.pi) - np.log(N) / 2 - np.log(len(TAU)); s.L = []
        for l in s.lam: w = 1 / np.sqrt(1 + l * d); B, r = A * w[:, None], t * w; s.L.append((B, B.T @ r, (B * B).sum(0), r @ r + e0, np.log(w).sum() + (np.log1p(-np.exp(ldense(p))) if l == 0 else ldense(p) - np.log(len(RHO))), {}))
        s.gc = s.c + np.array([[l[4]] for l in s.L]); s.pk = np.r_[lsub(np.arange(p + 1.), p), -np.inf]
    def rows(s, l, S):  # Gram rows B'B[:, S], cached
        B, *_, G = s.L[l]
        for j in S: G[j] = G[j] if j in G else B.T @ B[:, j]
        return np.array([G[j] for j in S]).reshape(len(S), s.p)
    def ev(s, l, t, R, ldA, k): zz, ld = s.L[l][3:5]; return s.c + ld - (s.N - 1) / 2 * np.log(np.maximum(zz - R, 1e-12 * zz)) - (k * np.log(TAU[t]) + ldA) / 2 + s.pk[k]
    def grid(s, S): return s.gc + slab(np.array([(B := l[0][:, S]).T @ B for l in s.L]), np.array([l[1][S] for l in s.L]), np.array([l[3] for l in s.L]), s.N) + s.pk[len(S)]  # exact log posterior of S at every (lam, tau)
    def post(s, S): k = tuple(sorted(S)); s.seen[k] = s.seen[k] if k in s.seen else s.grid(list(k)); return s.seen[k]  # grid, cached
    def proj(s, h, S):  # Gram rows, (G + 1 / tau)^-1, posterior mean of b on S
        P = s.rows(h[0], S); A = P[:, S] + np.eye(len(S)) / TAU[h[1]]; return P, A, (Ai := np.linalg.inv(A)), Ai @ s.L[h[0]][1][S]
    def nbr(s, h, S):  # exact log posterior of every add (p), delete (k), swap (k x p), and of S itself (rank-1 updates of A = G_S + 1 / tau)
        P, A, Ai, b = s.proj(h, S); (l, t), k = h, len(S); _, xy, gd, *_ = s.L[l]; R, ldA = xy[S] @ b, np.linalg.slogdet(A)[1]; U = Ai @ P; c = xy - b @ P; d = gd + 1 / TAU[t] - (U * P).sum(0); d[S] = 1.; g = c * c / d; ai = np.diag(Ai)
        add = s.ev(l, t, R + g, ldA + np.log(d), k + 1); add[S] = -np.inf
        if not k: return add, s.ev(l, t, R, ldA, k)
        q = ai[:, None] * d + U * U; sw = s.ev(l, t, R + g - (b[:, None] - U * (c / d)) ** 2 * d / q, ldA + np.log(q), k); sw[:, S] = -np.inf
        return np.r_[add, s.ev(l, t, R - b * b / ai, ldA + np.log(ai), k - 1), sw.ravel()], s.ev(l, t, R, ldA, k)
    def gain(s, h, S, C):  # log evidence gained by one more root for each row of C (raw columns; slab tau on the standardised column), given S and the dense term
        C = C - C.mean(1, keepdims=True); C = C / np.maximum(C.std(1, keepdims=True), 1e-300); P, A, Ai, b = s.proj(h, S); (l, t), k = h, len(S); a = C @ s.Q; w = a / np.sqrt(1 + s.lam[l] * s.d); PC = w @ s.L[l][0][:, S]
        xy = w @ (s.t / np.sqrt(1 + s.lam[l] * s.d)) + C @ s.yc - a @ s.t; d = (w * w).sum(1) + np.maximum(s.N - (a * a).sum(1), 0) + 1 / TAU[t] - ((PC @ Ai) * PC).sum(1); g = (xy - PC @ b) ** 2 / d; zz = s.L[l][3]; rs = zz - s.L[l][1][S] @ b
        return -(s.N - 1) / 2 * np.log1p(-np.minimum(g / rs, 1 - 1e-12)) - np.log(TAU[t] * d) / 2
    def coef(s, h, S):  # posterior mean of the standardised coefficients: b on S, plus u
        B, xy = s.L[h[0]][:2]; BS = B[:, S]; b = np.linalg.solve(BS.T @ BS + np.eye(len(S)) / TAU[h[1]], xy[S]); u = s.lam[h[0]] * (xy - B.T @ (BS @ b)) if h[0] else np.zeros(s.p); u[S] += b; return u
def swap(m, rng, h, S, cur):  # informed Metropolis-Hastings swap at fixed k and scale h (Barker weights of the exact ratios); cur = (all neighbour scores, lp, swap weights, their log sum)
    if not S or not np.isfinite(cur[3]): return S, cur
    w, z = cur[2:]; i = min(int(np.searchsorted(np.cumsum(np.exp(w - z)), rng.random())), len(w) - 1); j, o = i % m.p, i // m.p; T = [x for x in S if x != S[o]] + [j]
    if not np.isfinite(w[i]): return S, cur
    new = score(m, h, T); return (T, new) if np.log(rng.random()) < new[1] - cur[1] + new[2][(len(S) - 1) * m.p + S[o]] - new[3] - w[i] + z else (S, cur)
def score(m, h, S): n, lp = m.nbr(h, S); w = -np.logaddexp(0, lp - n[m.p + len(S):]); return n, lp, w, logsumexp(w) if S else 0.
def bridge(a, d):  # log Z_{k+1} / Z_k from the log ratios of every add of the size-k particles and every delete of the size-(k+1) particles (rows: particles; Bennett 1976)
    e = 0.
    for _ in range(20): e = e + logsumexp(-np.logaddexp(0, e - a)) - np.log(len(a)) - logsumexp(-np.logaddexp(0, -d - e)) + np.log(len(d))
    return e
GUIDES = [(0, t) for t in (1, 2, 3, 4, 5, 7)] + [(3, 2), (3, 4), (5, 3), (5, 5)]  # (lam, tau) indices
def grow(m, rng, P, R, drop=15.):
    """Sequential Monte Carlo over k = |S|, so no barrier in k has to be crossed. Each guide scale h has P particles S ~ p(S, h | y, k): R informed swaps, then one more input j with probability prop. to
    p(S + j, h | y), resampling by the sum of these; Z_{k+1, h} / Z_{k, h} by the bridge from both sizes. The scale is fixed along a path: a wrong S sits at a tiny tau or on the dense term, where swaps are blind.
    Then all samples of size k are reweighted to the full target (every scale): w(S) = sum_h p(S, h | y) / sum_g n_g p(S, g | y) / Z_{k, g}. -> log Z_k, mean beta and inclusion per k"""
    K = min(m.N // 3, 100, m.p); L = np.arange(P); q0 = m.post([]); lz, Bk, Ik, out = [], [], [], []; zg = {g: q0[g] for g in GUIDES}; top = dict(zg); Ps, up = {g: [[] for _ in L] for g in GUIDES}, {}
    for k in range(K + 1):
        X = []
        for g in list(Ps):
            ad, de = [], []
            for a in L[:1] if k == 0 else L:
                S = Ps[g][a]; cur = score(m, g, S)
                for _ in range(R if 0 < k < m.p else 1): S, cur = swap(m, rng, g, S, cur); X.append(S); ad.append(cur[0][:m.p] - cur[1]); de.append(cur[0][m.p:m.p + k] - cur[1])
                Ps[g][a] = S
            if k: zg[g] += bridge(up[g], np.array(de))
            up[g] = np.array(ad); last = up[g][np.arange(1, P + 1) * (len(ad) // P) - 1] if k else up[g][[0] * P]
            if k < m.p: lw = logsumexp(last, 1); an = np.searchsorted(np.cumsum(np.exp(lw - logsumexp(lw))), (L + rng.random()) / P).clip(0, P - 1); Ps[g] = [Ps[g][a] + [int(np.searchsorted(np.cumsum(np.exp(last[a] - lw[a])), rng.random()).clip(0, m.p - 1))] for a in an]
        q = np.array([m.post(S) for S in X]); n = len(X) / len(Ps); D = np.array([m.post(S) for S in {tuple(sorted(S)) for S in X}]); zg |= {g: max(zg[g], logsumexp(D[:, g[0], g[1]])) for g in Ps}  # Z_{k, g} >= the mass seen
        w = logsumexp(q, (1, 2)) - logsumexp([np.log(n) + q[:, g[0], g[1]] - zg[g] for g in Ps], 0); lz.append(logsumexp(w)); w = np.exp(w - lz[-1]); b, inc = np.zeros(m.p), np.zeros(m.p + 1)  # inc[p]: the dense term is on
        for i in np.flatnonzero(w > 1e-3 * w.max()): h = np.unravel_index(rng.choice(q[i].size, p=np.exp(q[i] - logsumexp(q[i])).ravel()), q[i].shape); b += w[i] * m.coef(h, X[i]); inc[slice(m.p) if h[0] and m.p <= K else X[i]] += w[i]; inc[-1] += w[i] * (h[0] > 0); out.append((lz[-1] + np.log(w[i]), tuple(int(v) for v in h), X[i]))
        Bk.append(b); Ik.append(inc); top = {g: max(top[g], zg[g]) for g in Ps}; Ps = {g: x for g, x in Ps.items() if zg[g] > top[g] - drop and (zg[g] > max(lz) - drop or zg[g] > top[g] - 5)}  # a path ends when it is far below its own maximum, or falling and negligible
        if not Ps: break
    return np.array(lz), np.array(Bk), np.array(Ik), out
def chain(m, rng, h, S, T):  # T steps of informed Metropolis-Hastings over add / delete / swap (Barker weights), the scale redrawn every 5 steps -> last state, (mean beta, inclusion, p(k))
    b, inc, pk, p = np.zeros(m.p), np.zeros(m.p + 1), np.zeros(m.p + 1), m.p; wt = lambda h, S: (lambda n, lp: (w := -np.logaddexp(0, lp - n), logsumexp(w), lp))(*m.nbr(h, S)); cur = wt(h, S)
    for t in range(T):
        if t % 5 == 0: q = m.post(S); g = divmod(int(rng.choice(q.size, p=np.exp(q - logsumexp(q)).ravel())), len(TAU)); cur = cur if g == h else wt(g, S); h = g
        w, z, lp = cur; k = len(S); i = min(int(np.searchsorted(np.cumsum(np.exp(w - z)), rng.random())), len(w) - 1); j, o = (i, None) if i < p else (None, i - p) if i < p + k else ((i - p - k) % p, (i - p - k) // p)
        V = [x for a, x in enumerate(S) if a != o] + ([j] if j is not None else []); n = len(V)
        if np.isfinite(w[i]) and n < m.N - 3:
            new = wt(h, V); back = p + n - 1 if o is None else S[o] if j is None else p + n + (n - 1) * p + S[o]
            if np.log(rng.random()) < new[2] - lp + new[0][back] - new[1] - w[i] + z: S, cur = V, new
        b += m.coef(h, S) / T; inc[slice(p) if h[0] and p <= min(m.N // 3, 100) else S] += 1 / T; inc[-1] += (h[0] > 0) / T; pk[len(S)] += 1 / T
    return h, S, (b, inc, pk)
def fit(X, y, seed=0, P=2, R=2, tol=.05, M=16, T=50, work=1.2e7):
    """Two independent SMC runs, pooled with weights Z. If their predictions differ by more than tol x noise sd: M chains started from the pooled weighted samples, T steps at a time, until the means of
    the even and the odd chains agree to tol, or M x steps x p reaches `work`. -> dict(a, beta: posterior mean equation; pip: P(j in S | y), where the dense term counts as S = all inputs if that is a reachable state (p <= K:
    the same function); dense: P(dense term on | y); support: pip > 3/4 (one false term costs three missed ones); S, h, lp: MAP; pk = p(k | y); logZ; gap; steps)"""
    m = Linear(X, y); Z = (X - m.mu) / m.sd; rng = np.random.default_rng((seed, 2)); runs = [grow(m, np.random.default_rng((seed, r)), P, R) for r in range(2)]; w = np.array([logsumexp(r[0]) for r in runs]); logZ, steps = logsumexp(w) - np.log(2), 0
    q = [np.exp(r[0] - logsumexp(r[0])) for r in runs]; E = [(a @ r[1], a @ r[2], np.pad(a, (0, m.p + 1 - len(a)))) for a, r in zip(q, runs)]; w = np.exp(w - logsumexp(w))
    def summary(E, w, F): res = y - m.ym - Z @ sum(a * e[0] for a, e in zip(w, E)); d = Z @ F / 2; return np.sqrt(d @ d / max(res @ res, 1e-12))
    gap = summary(E, w, E[0][0] - E[1][0])
    if gap > tol:
        out = [o for r in runs for o in r[3]]; v = np.array([o[0] for o in out]); at = np.searchsorted(np.cumsum(np.exp(v - logsumexp(v))), (np.arange(M) + rng.random()) / M).clip(0, len(v) - 1); C = [[*out[a][1:], 0.] for a in at]
        while gap > tol and M * (steps + T) * max(m.p, 1000) <= work:
            for c in C: h, S, new = chain(m, rng, *c[:2], T); c[:] = [h, S, [(steps * a + T * b) / (steps + T) for a, b in zip(c[2] or [0., 0., 0.], new)]]
            steps += T; E, w = [c[2] for c in C], np.ones(M) / M; gap = summary(E, w, np.mean([e[0] for e in E[::2]], 0) - np.mean([e[0] for e in E[1::2]], 0))
    beta, pip, pk = (sum(a * e[c] for a, e in zip(w, E)) for c in range(3)); (S, q), b = max(m.seen.items(), key=lambda t: t[1].max()), beta / m.sd
    return dict(a=m.ym - m.mu @ b, beta=b, pip=pip[:-1], dense=pip[-1], support=np.flatnonzero(pip[:-1] > .75), S=S, h=divmod(int(np.argmax(q)), len(TAU)), lp=q.max(), pk=pk, logZ=logZ, steps=steps, gap=gap, m=m)
