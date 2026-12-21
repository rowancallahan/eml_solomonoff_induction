"""ONE model: Bayesian pruning of a funnel-shaped EML graph (MCMC; svi_graph.py is the large-p SVI version of the same model).
  y ~ family(a + sum_k b_k root_k),  root_k = u_k(source_k),  k = 1..K,  K ~ Poisson(1) (truncated at kmax)
  node = op(u0(s0), u1(s1)),  op in OPS (eml + macros = proven EML subgraphs, bits from macro_eml.BITS),  u in UN
  sources: rational constants, x_j, ATOMS (precomputed deduped shallow subgraphs, e.g. macro_eml / wide_eml columns,
  each a collapsed subtree priced at its bits), and every node of an earlier layer (skip connections, sharing).
Prior: every node (live or dead) has p(config) = 2^-bits / Z, so dead nodes integrate out and the marginal of the live
  subgraph is 2^-bits(live); each root pointer 2^-bits / Z.  a, b (and sigma) collapsed under Zellner's g-prior (g = N):
  closed form for Gaussian and lognormal (= log link on log y, evidence with Jacobian, so the family is chosen by evidence); Laplace on IRLS pseudo-data at a pilot fit for Poisson (approximate).
  A wide sparse sum of shallow trees (wide_eml) = many roots on atoms; one deep tree (eml_svi) = one root on a node chain.
Moves (exact Gibbs / MH; notes/unified.md): gibbs (full conditional of one live categorical, all alternatives in one
  batched pass), grow/shrink (insert/remove a node on a live edge), radd/rdel (root birth/death, informed birth),
  pair (block Gibbs of two roots over ALL pairs of leaves + atoms: enumeration as a move), dead-node refresh, tempering."""
import numpy as np
from math import log, lgamma
from scipy.special import logsumexp
import macro_eml as M
np.seterr(all="ignore"); LN2, NAN = log(2), np.nan
OPS, UN = ("eml", "add", "sub", "mul", "div"), ("id", "ln", "exp", "sq", "sqrt", "inv", "neg", "sin", "cos")
CONSTS = (1., 2., 3., .5, 1 / 3, 1.5, .2, 5.)
OPB = np.array([1., M.BITS["add"], M.BITS["sub"], M.BITS["mul"], M.BITS["div"]]); UNB = np.r_[1., [1 + M.BITS[u] for u in UN[1:]]]
LPO, COMM = -LN2 * OPB - logsumexp(-LN2 * OPB), (False, True, False, True, False)
g_ = lambda c, v: np.where(c, v, NAN)
UF = (lambda v: v, lambda v: np.log(g_(v > 0, v)), lambda v: np.exp(g_(v < 50, v)), lambda v: v * v,
      lambda v: np.sqrt(g_(v >= 0, v)), lambda v: 1 / g_(np.abs(v) > 1e-12, v), lambda v: -v, np.sin, np.cos); NU = len(UN)
OF = (lambda a, b: np.exp(g_(a < 50, a)) - np.log(g_(b > 0, b)), np.add, np.subtract, np.multiply, lambda a, b: a / g_(np.abs(b) > 1e-12, b))
MOVES = dict(gibbs=.46, grow=.15, shrink=.15, radd=.08, rdel=.08, pair=.08)

def sample(rng, w):
    assert not np.isnan(w).any() and np.isfinite(w).any(), w
    c = np.cumsum(np.exp(w - w.max())); return min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), len(w) - 1)

class Graph:
    def __init__(s, X, y, widths=(6, 3), kmax=4, atoms=None, abits=(), names=(), ms=200, fam="gaussian", offset=0., pilot=None,
                 beta=1., seed=0, pre=None):
        N, p = X.shape; A = np.zeros((0, N)) if atoms is None else atoms
        s.N, s.p, s.M, s.nc, s.kmax, s.beta, s.fam, s.rng = N, p, len(A), len(CONSTS), kmax, beta, fam, np.random.default_rng(seed)
        s.S0 = s.nc + p + s.M; s.lay = np.repeat(np.arange(len(widths)), widths); s.n, s.nl = len(s.lay), len(widths); s.ns = s.S0 + s.n
        s.base = np.r_[np.outer(CONSTS, np.ones(N)), X.T, A]; s.names = [f"{c:.4g}" for c in CONSTS] + [f"x{j + 1}" for j in range(p)] + list(names)
        w, z, s.c0 = np.ones(N), (np.log(y) if fam == "lognormal" else y).astype(float), -np.log(y).sum() if fam == "lognormal" else 0.
        if fam == "poisson":  # Laplace: weighted LS on IRLS pseudo-data at the pilot mean (default: constant rate x exposure)
            mu = np.exp(offset) * y.mean() / np.mean(np.exp(offset)) * np.ones(N) if pilot is None else pilot; w, z = mu, np.log(mu) + (y - mu) / mu - offset
        s.sw, s.wm = np.sqrt(w), w / w.sum(); s.yc = s.sw * (z - z @ s.wm); s.yy = s.yc @ s.yc
        if fam != "poisson": s.c0 += lgamma((N - 1) / 2) - (N - 1) / 2 * np.log(np.pi * s.yy) - np.log(N) / 2  # full constant (+ Jacobian): families comparable
        sb = np.r_[np.full(s.nc + p, 1 + np.log2(s.nc + p)), 1 + np.asarray(abits, float)]
        s.alts = []  # per layer (roots = layer nl): alternative (source, unary) arrays, log prior, index; atoms at roots: unary id only
        for l in range(s.nl + 1):
            nodes = s.S0 + np.flatnonzero(s.lay < l); vis = np.r_[np.arange(s.S0 if l == s.nl else s.nc + p + min(ms, s.M)), nodes]
            src, u = np.repeat(vis, NU), np.tile(np.arange(NU), len(vis)); keep = ~((l == s.nl) & (((src >= s.nc + p) & (src < s.S0) & (u > 0)) | (src < s.nc)))
            b = np.r_[sb, np.full(s.n, 1 + np.log2(max(len(nodes), 1)))]; src, u = src[keep], u[keep]
            if l == s.nl: b = np.r_[np.zeros(s.nc), np.full(p, 1 + np.log2(p)), 2 + b[s.nc + p:]]  # root type code: leaf 1 bit, atom / node 3 bits
            lp = -LN2 * (b[src] + UNB[u])
            s.alts.append((src, u, lp - logsumexp(lp), {(int(v), int(c)): i for i, (v, c) in enumerate(zip(src, u))}))
        s.pool = np.r_[s.nc:s.S0]; s.lpp = np.array([s.lps(s.nl, (v, 0)) for v in s.pool])  # leaves + atoms (unary id) for the pair move
        s.Pc, s.Gp = pre if pre is not None else (lambda P: (P, P @ P.T))(s.cen(s.base[s.pool]))
        s.op = np.array([sample(s.rng, LPO) for _ in range(s.n)]); s.sl = np.array([[s.draw(l), s.draw(l)] for l in s.lay]).reshape(s.n, 2, 2)
        s.R = [(s.nc + int(np.argmax(np.abs(s.Pc[:p] @ s.yc))), 0)]; s.refresh()

    def draw(s, l): i = sample(s.rng, s.alts[l][2]); return (int(s.alts[l][0][i]), int(s.alts[l][1][i]))
    def lps(s, l, su): return s.alts[l][2][s.alts[l][3][(int(su[0]), int(su[1]))]]
    def vis(s, d): return s.alts[s.lay[d]][0][s.alts[s.lay[d]][1] == 0]
    def lpnode(s, q): return LPO[s.op[q]] + s.lps(s.lay[q], s.sl[q, 0]) + s.lps(s.lay[q], s.sl[q, 1])
    def prior(s): return sum(s.lpnode(q) for q in range(s.n)) + sum(s.lps(s.nl, r) for r in s.R)
    def cen(s, F): return (F - (F @ s.wm)[..., None]) * s.sw
    def forward(s, X=None, atoms=None, cv=None):  # values of every source; cv {(q, k): value} overrides constant slots (refits)
        V = s.base.copy() if X is None else np.r_[np.outer(CONSTS, np.ones(len(X))), X.T, np.reshape(atoms, (-1, len(X)))]
        V = np.r_[V, np.zeros((s.n, V.shape[1]))]
        for q in range(s.n):
            V[s.S0 + q] = OF[s.op[q]](*[UF[u](V[v] if cv is None or (q, k) not in cv else cv[q, k] + 0 * V[0]) for k, (v, u) in enumerate(s.sl[q])])
        return V
    def roots(s, V): return np.array([UF[u](V[v]) for v, u in s.R])
    def refresh(s): s.V = s.forward(); s.Fr = s.roots(s.V); s.LL = s.ll(s.Fr[None])[0]; s.P = s.prior()
    def save(s): return (s.op.copy(), s.sl.copy(), list(s.R), s.V, s.Fr, s.LL, s.P)
    def restore(s, o): s.op, s.sl, s.R, s.V, s.Fr, s.LL, s.P = o
    def mh(s, la, old):
        if not (np.isfinite(s.LL) and np.log(s.rng.random()) < la): s.restore(old)

    def lev(s, R, K):  # log evidence from the explained (whitened) sum of squares R with K collapsed root coefficients
        if s.fam == "poisson": return s.N / (1 + s.N) * R / 2 - K / 2 * np.log1p(s.N)
        return s.c0 + (s.N - 1 - K) / 2 * np.log1p(s.N) - (s.N - 1) / 2 * np.log1p(s.N * np.maximum(1 - R / s.yy, 1e-15))
    def ok(s, F): return np.isfinite(F).all(-1) & (np.abs(F).max(-1) < 1e12)
    def ll(s, F):  # F (A, K, N) -> (A,)
        ok = s.ok(F).all(-1); Fc = s.cen(np.where(ok[:, None, None], F, 0)); nr = np.linalg.norm(Fc, axis=-1)
        ok &= (nr > 1e-8 * np.linalg.norm(np.where(ok[:, None, None], F, 0) * s.sw, axis=-1) + 1e-300).all(-1); Fn = Fc / np.where(nr > 0, nr, 1)[..., None]
        G, c = Fn @ np.swapaxes(Fn, -1, -2), Fn @ s.yc; ok &= np.linalg.det(G) > 1e-6; G[~ok] = np.eye(F.shape[1])
        return np.where(ok, s.lev((c * np.linalg.solve(G, c[..., None])[..., 0]).sum(-1), F.shape[1]), -np.inf)
    def ll1(s, Ff, B):  # fixed roots Ff (K-1, N) plus one batched root B (A, N): rank-1 update, O(A N K)
        Q = np.linalg.qr(s.cen(Ff).T)[0] if len(Ff) else np.zeros((s.N, 0)); ok = s.ok(B); Bc = s.cen(np.where(ok[:, None], B, 0))
        Bp = Bc - (Bc @ Q) @ Q.T; r = s.yc - Q @ (Q.T @ s.yc); d = (Bp ** 2).sum(-1); ok &= d > 1e-6 * (Bc ** 2).sum(-1) + 1e-300
        return np.where(ok, s.lev(s.yy - r @ r + (Bp @ r) ** 2 / np.where(ok, d, 1), len(Ff) + 1), -np.inf)
    def llb(s, Bs):  # Bs: per root None (unchanged) or (A, N) batch
        bi = [k for k, B in enumerate(Bs) if B is not None]
        if len(bi) == 1: return s.ll1(np.delete(s.Fr, bi[0], 0), Bs[bi[0]])
        return s.ll(np.stack([B if B is not None else np.broadcast_to(s.Fr[k], Bs[bi[0]].shape) for k, B in enumerate(Bs)], 1))
    def scan(s, m, Bm, L):  # source m takes batch values Bm (A, N): recompute live descendants, return log evidence (A,)
        vals = {m: Bm}
        for q in np.flatnonzero(L):
            if s.S0 + q > m and (s.sl[q, 0, 0] in vals or s.sl[q, 1, 0] in vals):
                vals[s.S0 + q] = OF[s.op[q]](*[UF[u](vals.get(v, s.V[v])) for v, u in s.sl[q]])
        return s.llb([UF[u](vals[v]) if v in vals else None for v, u in s.R])
    def svals(s, l):  # values of every alternative (source, unary) of layer l
        src, u = s.alts[l][:2]; B = np.empty((len(src), s.N))
        for k in np.unique(u): B[u == k] = UF[k](s.V[src[u == k]])
        return B

    def live(s):
        L = np.zeros(s.n, bool); st = [v for v, _ in s.R]
        while st:
            q = st.pop() - s.S0
            if q >= 0 and not L[q]: L[q] = True; st += list(s.sl[q, :, 0])
        return L
    def edges(s, L): return [(-1, k) for k in range(len(s.R))] + [(q, k) for q in np.flatnonzero(L) for k in (0, 1)]
    def get(s, e): return s.R[e[1]] if e[0] < 0 else tuple(s.sl[e])
    def put(s, e, su):
        if e[0] < 0: s.R[e[1]] = (int(su[0]), int(su[1]))
        else: s.sl[e] = su
    def shrinkable(s, L):
        c = np.bincount([v for e in s.edges(L) for v in [s.get(e)[0]]], minlength=s.ns)
        return [e for e in s.edges(L) if s.get(e)[0] >= s.S0 and c[s.get(e)[0]] == 1]
    def elig(s, e, L):
        v = s.get(e)[0]; lo = s.lay[v - s.S0] if v >= s.S0 else -1
        return np.flatnonzero(~L & (s.lay > lo) & (s.lay < (s.nl if e[0] < 0 else s.lay[e[0]])))

    def gibbs(s):
        L = s.live(); Vs = [(-1, k) for k in range(len(s.R))] + [(q, k) for q in np.flatnonzero(L) for k in range(3)]
        q, k = Vs[s.rng.integers(len(Vs))]; old = s.save()
        if q < 0:
            src, u, lp, _ = s.alts[-1]; i = sample(s.rng, s.beta * s.llb([s.svals(s.nl) if j == k else None for j in range(len(s.R))]) + lp); s.R[k] = (int(src[i]), int(u[i]))
        elif k == 2:
            a, b = [UF[u](s.V[v]) for v, u in s.sl[q]]; s.op[q] = sample(s.rng, s.beta * s.scan(s.S0 + q, np.stack([f(a, b) for f in OF]), L) + LPO)
        else:
            src, u, lp, _ = s.alts[s.lay[q]]; B = s.svals(s.lay[q]); o = UF[s.sl[q, 1 - k, 1]](s.V[s.sl[q, 1 - k, 0]])
            i = sample(s.rng, s.beta * s.scan(s.S0 + q, OF[s.op[q]](B, o) if k == 0 else OF[s.op[q]](o, B), L) + lp); s.sl[q, k] = (src[i], u[i])
        s.refresh(); s.mh(log(len(Vs)) - log(len(s.R) + 3 * s.live().sum()), old)  # choosing among live variables: MH for the count

    def gw(s, e, d, L):  # log f(x') - log f(x) for every insertion of dead node d = op(new, old) | op(old, new) on edge e
        (v, u), (src, uu, lp, ix) = s.get(e), s.alts[s.lay[d]]
        if (v, 0) not in ix: return None
        vis, lp0 = src[uu == 0], lp[uu == 0]; nw, od = s.V[vis], s.V[v]; Be = UF[u](np.concatenate([f(nw, od) for f in OF] + [f(od, nw) for f in OF]))
        if e[0] < 0: ll = s.llb([Be if j == e[1] else None for j in range(len(s.R))])
        else: q, k = e; o = UF[s.sl[q, 1 - k, 1]](s.V[s.sl[q, 1 - k, 0]]); ll = s.scan(s.S0 + q, OF[s.op[q]](Be, o) if k == 0 else OF[s.op[q]](o, Be), L)
        le = s.nl if e[0] < 0 else s.lay[e[0]]
        return s.beta * (ll - s.LL) + np.tile(np.add.outer(LPO, lp0).ravel(), 2) + lp[ix[v, 0]] - s.lpnode(d) + s.lps(le, (s.S0 + d, u)) - s.lps(le, (v, u))
    def grow(s):
        L = s.live(); E = s.edges(L); e = E[s.rng.integers(len(E))]; D = s.elig(e, L)
        if not len(D): return
        d = D[s.rng.integers(len(D))]; w = s.gw(e, d, L)
        if w is None: return
        vis = s.vis(d); i = sample(s.rng, w); A1 = len(vis); o, op, src = i // (5 * A1), (i // A1) % 5, vis[i % A1]
        old, lpold, (v, u) = s.save(), s.lpnode(d), s.get(e)
        s.op[d] = op; s.sl[d, o] = (src, 0); s.sl[d, 1 - o] = (v, 0); s.put(e, (s.S0 + d, u)); s.refresh()
        s.mh(w[i] - log(len(s.shrinkable(s.live()))) - LN2 + lpold + log(len(E) * len(D)) - w[i] + logsumexp(w), old)
    def shrink(s):
        L = s.live(); Sh = s.shrinkable(L)
        if not Sh: return
        e = Sh[s.rng.integers(len(Sh))]; d = s.get(e)[0] - s.S0; j = s.rng.integers(2)
        if s.sl[d, 0, 1] or s.sl[d, 1, 1]: return  # grow only creates nodes with identity slots
        old, dop, dsl, u = s.save(), s.op[d], s.sl[d].copy(), s.get(e)[1]
        if (int(dsl[j, 0]), int(u)) not in s.alts[s.nl if e[0] < 0 else s.lay[e[0]]][3]: return
        s.put(e, (dsl[j, 0], u)); s.op[d] = sample(s.rng, LPO); s.sl[d] = [s.draw(s.lay[d]), s.draw(s.lay[d])]; s.refresh()
        L2 = s.live(); E2, D2, w = s.edges(L2), s.elig(e, L2), s.gw(e, d, L2); vis = s.vis(d)
        if w is None or d not in D2: return s.restore(old)
        i = (1 - j) * 5 * len(vis) + dop * len(vis) + int(np.flatnonzero(vis == dsl[1 - j, 0])[0])
        s.mh(-w[i] - log(len(E2) * len(D2)) + w[i] - logsumexp(w) + log(len(Sh)) + LN2 - s.lpnode(d), old)
    def radd(s):
        if len(s.R) >= s.kmax: return
        src, u, lp, _ = s.alts[-1]; w = s.beta * (s.ll1(s.Fr, s.svals(s.nl)) - s.LL) + lp; i = sample(s.rng, w); old = s.save()
        s.R.append((int(src[i]), int(u[i]))); s.refresh(); s.mh(-log(len(s.R)) + logsumexp(w), old)
    def rdel(s):
        K = len(s.R)
        if K <= 1: return
        old = s.save(); r = s.R.pop(s.rng.integers(K)); s.refresh(); lp = s.alts[-1][2]
        w = s.beta * (s.ll1(s.Fr, s.svals(s.nl)) - s.LL) + lp; s.mh(-logsumexp(w) + log(K), old)
    def pair(s):  # exact block Gibbs of 2 roots over all pairs in the pool (accepted with prob 1, notes/unified.md)
        K = len(s.R)
        if K < 2: return
        i, j = s.rng.choice(K, 2, replace=False); keep = np.array([s.Fr[t] for t in range(K) if t not in (i, j)]).reshape(-1, s.N)
        Q = np.linalg.qr(s.cen(keep).T)[0]; PQ = s.Pc @ Q; C = s.Gp - PQ @ PQ.T; r = s.yc - Q @ (Q.T @ s.yc); c = s.Pc @ r; dg = np.diag(C)
        den = np.outer(dg, dg) - C ** 2; ok = den > 1e-6 * np.outer(dg, dg) + 1e-300; ok[np.tril_indices(len(c))] = False
        E = (np.outer(c * c, dg) + np.outer(dg, c * c) - 2 * np.outer(c, c) * C) / np.where(ok, den, 1)
        w = np.where(ok, s.beta * s.lev(s.yy - r @ r + E, K) + s.lpp[:, None] + s.lpp[None], -np.inf)
        if not np.isfinite(w).any(): return
        a, b = np.unravel_index(sample(s.rng, w.ravel()), w.shape); old = s.save(); s.R[i], s.R[j] = (int(s.pool[a]), 0), (int(s.pool[b]), 0)
        s.refresh(); s.mh(0., old)  # (rejects only numerically degenerate draws)
    def dead(s):  # exact Gibbs for a dead node: its conditional is its prior
        D = np.flatnonzero(~s.live())
        if len(D): d = D[s.rng.integers(len(D))]; s.op[d] = sample(s.rng, LPO); s.sl[d] = [s.draw(s.lay[d]), s.draw(s.lay[d])]; s.refresh()
    def step(s, mv=MOVES): getattr(s, s.rng.choice(list(mv), p=np.array(list(mv.values())) / sum(mv.values())))(); s.dead()

    def expr(s, v, u=0):
        if v < s.S0: e = s.names[v]
        else:
            q = v - s.S0; a, b = [s.expr(*su) for su in s.sl[q]]; a, b = sorted((a, b)) if COMM[s.op[q]] else (a, b); e = f"{OPS[s.op[q]]}({a}, {b})"
        return f"{UN[u]}({e})" if u else e
    def key(s): return " + ".join(sorted(s.expr(v, u) for v, u in s.R))
    def lm(s): return s.LL + sum(s.lpnode(q) for q in np.flatnonzero(s.live())) + sum(s.lps(s.nl, r) for r in s.R)  # live-marginal log posterior
    def state(s): return (s.op.copy(), s.sl.copy(), list(s.R))
    def set(s, st): s.op, s.sl, s.R = st[0].copy(), st[1].copy(), list(st[2]); s.refresh()

def run(X, y, sweeps=150, chains=4, betas=(1., .3), steps=10, mv=MOVES, seed=0, init=None, **kw):
    """chains x parallel-tempering ladders; returns {graph key: dict(lm, key, state, visits)}, per-chain cold traces."""
    out, traces, pre = {}, [], None
    for c in range(chains):
        G = []
        for t, b in enumerate(betas): G.append(Graph(X, y, beta=b, seed=seed * 1000 + 10 * c + t, pre=pre, **kw)); pre = (G[0].Pc, G[0].Gp)
        if init is not None: [g.set(init) for g in G]
        tr = []
        for it in range(sweeps):
            for g in G:
                for _ in range(steps): g.step(mv)
            if len(G) > 1:
                t = G[0].rng.integers(len(G) - 1); a, b = G[t], G[t + 1]
                if np.log(a.rng.random()) < (a.beta - b.beta) * (b.LL - a.LL): sa = a.save(); a.restore(b.save()); b.restore(sa)
            g = G[0]; L = g.live(); gk = (g.key(), tuple(sorted(g.R)), tuple((q, g.op[q], *g.sl[q].ravel()) for q in np.flatnonzero(L)))
            if gk not in out: out[gk] = dict(lm=g.lm(), key=g.key(), state=g.state(), visits=0, chain=c)
            out[gk]["visits"] += it >= sweeps // 5; tr.append((g.lm(), g.key(), len(g.R), int(L.sum())))
        traces.append(tr)
    return out, traces
