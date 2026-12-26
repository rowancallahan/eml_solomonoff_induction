"""Search for the posterior of model.py. Graphs are scored only by Model.score (through `state`, cached); its work, res and design also serve the fast scores. The rest here builds proposals and starts: it can be replaced without changing the model.
Inference: peel (every node is a sparse regression given the rest) finds states and fills the pool; MH on the exact target (fast scores only build proposals): informed add / delete / swap over the pool, block moves,
  deep (informed contexts around any subtree), unary / exp wrap, tempering, chains; fast() puts them together. notes/synthesis.md, notes/graph_v2.md."""
import numpy as np, time, model; from collections import Counter; from math import log, lgamma, comb; from types import SimpleNamespace as NS; from fractions import Fraction; from scipy.special import logsumexp; from model import *
MOVES = dict(informed=.45, block=.25, wrap=.1, deep=.04)
def sample(rng, w):
    assert not np.isnan(w).any() and np.isfinite(w).any(), w
    c = np.cumsum(np.exp(w - w.max())); return min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), len(w) - 1)
def grammar(vs, level):
    """Shallow trees from the graph's own node types over variables vs. level -1: leaves; 0: unary + products; 1: depth 1; 2: depth 2; levels 1, 2 add ln(.), ln(. + c) and 1 / (. + c) on top."""
    L0 = [("x", j) for j in vs]; C0 = [("sc", a) for a in L0]; A = ("add", "sub", "mul", "div")
    pair = lambda b, P, Q: [(b, a, c) for a in P for c in Q if (repr(a) < repr(c) if b in COMM else a != c)]
    if level < 0: return L0 + (pair("mul", L0, L0) if level > -1 else [])  # -1: leaves; LIN = -.5: leaves + pairwise products (the linear special case)
    L1u = [(u, a) for u in U for a in L0] + [(u, c) for u in ("sin", "cos", "exp") for c in C0]
    if level == 0: return L0 + L1u + pair("mul", L0, L0)
    L1 = L1u + [e for b in A for e in pair(b, L0, L0)] + [("add", a, c) for a in L0 for c in C0 if a != c[1]]; G = L0 + L1
    if level == 2:
        G = G + [(u, a) for u in U for a in L1 if not (u in ("exp", "ln") and a[0] in ("exp", "ln"))] + [e for b in A for e in pair(b, L1u, L1u)] \
            + [(b, a, f) for b in A for a in L0 + C0 for f in L1 if not (a[0] == "sc" and b in ("mul", "div"))] + [("div", f, a) for a in L0 for f in L1]
    G = G + [("ln", g) for g in G if g[0] != "exp"] + [(w, ("sh", g)) for w in ("ln", "inv") for g in G]
    return [e for e in dict.fromkeys(map(canon, G)) if nth(e) <= 2]
def fkey(v):  # fingerprint of a column up to a + b * column (None: constant or not finite)
    f = v - v.mean(); m = f[np.argmax(np.abs(f))]; return np.round(f / m, 7).tobytes() if np.isfinite(v).all() and abs(m) > 1e-9 * (1 + np.abs(v).max()) else None
LIB = {}  # the last 2 libraries: they depend on X and w only, so every noise model of one data set shares them
def library(X, vs, level, cap, P, t_end=INF):  # None: not finished by t_end (never kept: an unfinished one would change later runs)
    k = (X.tobytes(), X.shape, tuple(vs), level, cap, P.key); l = LIB.pop(k, None) or _lib(*k[:5], P, t_end)
    if l: LIB[k] = l; [LIB.pop(q) for q in list(LIB)[:-2]]
    return l
def _lib(Xb, shape, vs, level, cap, P_, t_end):
    """Grammar trees x constant grids, deduped up to a + b * column on 48 points -> [(tree, theta, None, bits)] (no columns: build re-evaluates them), {fingerprint: tree}, points"""
    X = np.frombuffer(Xb).reshape(shape); N, p = shape; P = np.r_[X, np.random.default_rng(0).uniform(X.min(0), X.max(0), (16, p))]; keep = {}; fp = np.r_[:min(N, 32), N:N + 16]
    for b, e in sorted(((bits([e], p, P_.w, P_), e) for e in grammar(vs, level)), key=lambda t: t[0]):
        if time.time() > t_end: return None
        for v, th in variants(e, P, None, cap, {}):  # a memo per tree: one shared across trees holds every subtree column (GBs at N >= 1000)
            if (k := fkey(v[fp])) is not None: keep.setdefault(k, (e, th, None, b))
    if level == 2:  # a class is represented by its cheapest tree, in the grammar or not (eml(x, z), not exp(x) - ln(z)): all constant-free trees of up to 5 symbols
        T = {1: [("x", j) for j in vs] + [("1",)]}
        for n in (2, 3, 4, 5): T[n] = [(u, a) for u in U for a in T[n - 1]] + [(b, a, c) for i in range(1, n - 1) for b in B for a in T[i] for c in T[n - 1 - i] if b not in COMM or repr(a) <= repr(c)]
        for b, e in ((bits([e], p, P_.w, P_), canon(e)) for n in T for e in T[n]):
            if time.time() > t_end: return None
            if (k := fkey(ev(e, P, None)[fp])) in keep and b < keep[k][3] - 1e-9: keep[k] = (e, (), None, b)
    rep = {k: l[0] for k, l in keep.items() if not l[1]}
    return list(keep.values()), rep, P[fp]
class Model(model.Model):
    exp = True  # propose the exp output
    def __init__(s, X, y, noise="normal", w=SHARE, prior={}): super().__init__(X, y, noise, w, prior); s.cache, s.rep, s.t_end, s.budget, s.max_gb, s.extra = {}, {}, INF, INF, 8, []  # t_end: wall-clock deadline; max_gb: memory the deep move may plan for
    def state(s, top, items):
        """model.score, cached (passed constants unused)."""
        trees = tuple(sorted((e for e, _ in items), key=repr)); k = (top, trees)
        if k not in s.cache and (time.time() < s.t_end or not trees):  # past the deadline nothing new is fitted (the constant model excepted): an unscored structure is a -inf state, not cached
            ok = all(nth(e) or not s.rep or s.rep.get(fkey(ev(e, s.Pf, None)), e) == e for e in trees)  # one tree per affine class: a constant-free root equal (up to a + b *) to a cheaper library tree is not a state
            s.cache[k] = s.score(top, trees) if ok else State(top, trees, -INF, s.lprior(top, trees), None)
        return s.cache.get(k) or State(top, trees, -INF, s.lprior(top, trees), None)
    def finite(s, S=None):  # the scored equations (or those of S) that are finite on the box of the training inputs. The posterior is conditioned on that: the sampler visits the wider space; answer, logZ, mass and averages use only this set
        lo, hi, t = s.X.min(0), s.X.max(0), s.late(); C, ok = [st for st in (s.cache.values() if S is None else S) if st.lp > -INF], set()
        for st in sorted(C, key=lambda x: -x.lp):  # best first; past the deadline the rest is left out as soon as one is proven
            if time.time() > t and ok: break
            if all(finite(e, lo, hi, th) for e, th in st.items()): ok.add(id(st))
        return [st for st in C if id(st) in ok]
    def icept(s, st):
        """The reported equation with or without its intercept (additive output; normal noise, lognormal on log y; not Poisson, not the exp output: there the constant is the scale). Not part of the score or the search.
        Bayes factor of the constant as one more column of the g-prior, g = N, y not centred, equal odds: it is dropped if N/2 (ln(1 + N rss0 / z'z) - ln(1 + N rss / z'z)) <= ln(1 + N) / 2, rss0 from a full refit. No time left: it stays."""
        K, z, t, best = len(st.trees), s.z @ s.z, s.late(), None
        if st.top or not K or s.noise == "poisson": return st
        rss = lambda v: (r := s.res(0, s.wh(s.design(st.trees, v[1 + K:]) @ v[:1 + K]))) @ r
        for d in range(-1, model.NST if any(map(nth, st.trees)) else 0):  # starts: the constants found, then those of Model.score
            if time.time() > t: return st
            th = [tuple(c for _, q in st.items() for c in q)] if d < 0 else [s.init(e, d + 4 * st.trees[:i].count(e)) for i, e in enumerate(st.trees)]
            l, v, _ = s.fit(0, st.trees, np.array([c for q in th for c in q], float), a=0) if None not in th else (-INF, None, None)
            if l > -INF and (best is None or l > best[0]): best = l, np.r_[0., v]
        if best is None or s.N / 2 * (np.log1p(s.N * rss(best[1]) / z) - np.log1p(s.N * rss(st.v) / z)) > np.log1p(s.N) / 2: return st
        q = State(0, st.trees, st.lev, st.lpr, best[1]); return q if s.finite([q]) else st
    def late(s): return max(s.t_end, time.time() + .02 * s.budget)  # end of a step after the search: the time that is left, at least 2% of the budget
    def adopt(s, st):  # a state found by peel: its class representatives, scored from the fixed starts and from the constants found, the better optimum counts
        x = s.state(st.top, [(e if nth(e) else s.rep.get(fkey(ev(e, s.Pf, None)), e), th) for e, th in st.items()])
        if st.lp > x.lp + 1e-9 and x.trees == st.trees:  # the value counted is that of a refit from these constants (a fit that stopped early can hide a rank-deficient optimum)
            l, v, _ = s.fit(st.top, st.trees, st.v[1 + len(st.trees):])
            if np.isfinite(l) and l > x.lev: s.cache[st.top, st.trees] = x = State(st.top, st.trees, l, s.lprior(st.top, st.trees), v)
        return x
    def polish(s, st):  # greedy on exact scores: replace a free constant by a nearby small rational, or drop its node (then use the class representative)
        rep = lambda e: e if nth(e) else s.rep.get(fkey(ev(e, s.Pf, None)), e)
        while True:
            best, it = st, st.items()
            for k, (e, th) in enumerate(it):
                for i, q in enumerate([q for q in nodes(e) if free(sub(e, q))]):
                    R = [r for r in {Fraction(round(th[i] * d), d) for d in (1, 2, 3, 4)} - {0} if abs(r - th[i]) < .05 * abs(th[i])]
                    for e2 in [sub(e, q, (*sub(e, q), r)) for r in R] + [sub(e, q, sub(e, q)[1])]:
                        c = s.state(st.top, [x if j != k else (rep(canon(e2)), th[:i] + th[i + 1:] if rep(canon(e2)) == e2 else None) for j, x in enumerate(it)]); best = max(best, c, key=lambda x: x.lp)
            if best is st: return st
            st = best
    def cen(s, t, F): W, F = s.W[t], s.wh(F); return (F - (F @ W.wm)[..., None]) * W.sw
    def pre(s, t, R, d):  # fast log evidence (up to a constant) from the explained working sum of squares R
        if s.noise == "poisson": return -(s.W[t].zz - R) / 2 - d / 2 * np.log(s.N)
        e = np.maximum(1 - R / s.W[t].zz, 1e-15)
        if s.P.g == "hyper":  # interpolated in log(rss / tss), one table per number of coefficients (proposals only; scores integrate)
            e, d = np.broadcast_arrays(np.asarray(e, float), d); T = s.__dict__.setdefault("hg", {}); x = np.linspace(np.log(1e-15), 0, 2000); out = np.empty(e.shape)
            for k in np.unique(d).astype(int):
                if k not in T: T[k] = np.array([model.hyper(s.N, s.N - 1, k, q, 150)[2] for q in np.exp(x)]) if k > 0 else 0 * x
                i = d == k; out[i] = np.interp(np.log(np.minimum(e[i], 1.)), x, T[k])
            return out
        return (s.N - 1 - d) / 2 * np.log1p(s.N) - (s.N - 1) / 2 * np.log1p(s.N * e)
    def build(s, vs=None, level=None, keep=None, T=600):  # s.extra: trees found by peel, always in the pool
        p = s.p; vs = list(range(p)) if vs is None else list(vs); level = (2 if len(vs) <= 4 else 1 if len(vs) <= 12 else 0) if level is None else level; keep = keep or (600 if p <= 2 else 900)
        late = lambda: "pt" in s.__dict__ and time.time() > s.t_end  # past the deadline the pool that exists is kept (the first one is always built)
        L = library(s.X, vs, level, 48 if p <= 2 else 16, s.P, s.t_end if "pt" in s.__dict__ else INF)
        if L is None or late(): return
        ents, rep, s.Pf = L; s.rep = rep | s.rep; ents = ents + [(("x", j), (), s.X[:, j], bits([("x", j)], p, s.w, s.P)) for j in range(p) if j not in vs]
        new = {canon(e): th for e, th in s.extra}; ents = [l for l in ents if l[0] not in new] + [(e, th, None, bits([e], p, s.w, s.P)) for e, th in new.items()]
        s.tops, s.W, s.T = ((0, 1) if s.exp and (s.y > 0).mean() > .5 else (0,)), {}, T; lb = np.array([l[3] for l in ents])  # exp top is only proposed when most of y is positive (its prior mass elsewhere is negligible)
        def space(t, mu=None): w, r = s.work(t, mu); W = NS(sw=np.sqrt(w), wm=w / w.sum()); W.tc = W.sw * (r - r @ W.wm); W.zz = W.tc @ W.tc; s.W[t] = W
        def gram(t): W = s.W[t]; W.Pc = s.cen(t, Phi[o]); W.G = W.Pc @ W.Pc.T; W.xy = W.Pc @ W.tc; W.gd = np.diag(W.G).copy()
        [space(t) for t in s.tops]
        sel = set(range(len(ents))) if len(ents) <= keep else set(np.argsort(lb, kind="stable")[:keep // 3].tolist()) | {i for i, l in enumerate(ents) if shallow(l[0]) or l[0] in new}
        col = lambda ix: np.array([ev(ents[i][0], s.X, iter(ents[i][1])) for i in ix]).reshape(len(ix), s.N)
        def An(t, F): A = s.cen(t, F); return A / (np.linalg.norm(A, axis=1)[:, None] + 1e-300)
        def scan(f, n=2 ** 22 // s.N + 1):  # f(top, normalised centred columns) per chunk of n entries, each chunk evaluated once (lazy map): memory O(n x N)
            R = [[f(t, An(t, F)) for t in s.tops] for F in map(lambda i: col(range(i, min(i + n, len(ents)))), (i for i in range(0, len(ents), n) if not i or not late()))]; return {t: np.concatenate([r[a] for r in R]) for a, t in enumerate(s.tops)}
        C0 = scan(lambda t, A: A @ s.W[t].tc) if len(ents) > keep else {}; Q = {}
        if late(): return
        for t in C0:  # residuals after strong / cheap single columns
            r0, c0 = s.W[t].tc, C0[t]; J = [*np.argsort(-np.abs(c0))[:20], *np.argsort(lb, kind="stable")[:30]]; Q[t] = [r / np.linalg.norm(r) for r in [r0] + [r0 - c0[j] * a for j, a in zip(J, An(t, col(J)))]]
        S = scan(lambda t, A: np.max([np.abs(A @ q) for q in Q[t]], 0)) if len(ents) > keep else {}
        if late(): return
        for t in S:  # screen: best |corr| with the working response and with residuals after strong / cheap single columns
            per, n = {}, 0
            for i in np.argsort(-(S[t] * np.sqrt(s.N) - LN2 * lb / 4)):
                per[ents[i][0]] = per.get(ents[i][0], 0) + 1
                if per[ents[i][0]] <= 4: sel.add(int(i)); n += 1
                if n >= keep // 3: break
        E = [(l[0], l[1], c, l[3]) for l, c in zip([ents[i] for i in sorted(sel)], col(sorted(sel)))]
        n0 = len(E)
        for t in s.tops:  # one refined variant per tree with constants and top: the constants of its exact single-root fit (fast scores of singles become near exact)
            Pc = s.cen(t, np.array([l[2] for l in E[:n0]])); g = np.nan_to_num((Pc @ s.W[t].tc) ** 2 / (Pc ** 2).sum(1)); best = {}
            for i in np.argsort(g): best[E[i][0]] = i
            for e, i in best.items():
                if E[i][1] and np.isfinite((st := s.state(t, [(e, E[i][1])])).lev): th = tuple(st.v[2:]); E.append((e, th, ev(e, s.X, iter(th)), E[i][3]))
        if late(): return
        E.sort(key=lambda l: repr(l[0])); Phi, lb = np.array([l[2] for l in E]), np.array([l[3] for l in E]); o = slice(None)
        s.pt = list(dict.fromkeys(l[0] for l in E)); s.tix = {e: j for j, e in enumerate(s.pt)}; s.tid = np.array([s.tix[l[0]] for l in E])
        s.starts = np.searchsorted(s.tid, np.arange(len(s.pt))); s.ends = np.r_[s.starts[1:], len(E)]
        s.pth, s.bE, s.nE = [l[1] for l in E], lb, np.array([len(l[1]) for l in E]); s.eix = {e: int(s.starts[j]) for e, j in s.tix.items() if not nth(e)}
        s.I, best = {}, []
        for t in s.tops:  # screen per top: fast scores of singles and pairs; second pass around the best exact fit (IRLS pilot); best entries rescored exactly
            for pas in (1,) if (s.noise, t) in (("normal", 0), ("lognormal", 1)) else (0, 1):
                gram(t); s.I[t] = I = s.tables(t, s.state(t, []), 1.); top = np.r_[np.argsort(-I[2])[:20], len(I[2]) + np.argsort(-I[3].ravel())[:20]]
                ex = [s.state(*s.dec(i, t)) for i in top]; b = max(ex, key=lambda st: st.lp); K = len(b.trees)
                eta = s.design(b.trees, b.v[1 + K:]) @ b.v[:1 + K] if np.isfinite(b.lp) else None  # refresh the pilot only if it fits well (IRLS is local)
                if pas == 0 and eta is not None and (r := s.res(t, eta)) @ r < .01 * s.zz * (1 if s.noise != "poisson" else s.N / s.zz): space(t, np.exp(np.minimum(eta, 700)) if t else eta)
            best += ex
        s.best = max(best + [s.state(0, [])] * int(time.time() > s.t_end), key=lambda st: st.lp)  # starting state: the best exactly scored screen entry over both tops
    def greedy(s, kmax):  # forward selection on the fast scores (top 0): the exact states along the path (initialisation only)
        st, path = s.state(0, []), []
        for _ in range(kmax):
            c, d = s.proj(0, st)[4:6]; g = np.nan_to_num(c * c / d, nan=-1.); g[np.isin(s.tid, [s.tix[e] for e in st.trees])] = -1; i = int(np.argmax(g)); st = s.state(0, st.items() + [(s.pt[s.tid[i]], s.pth[i])])
            if st.lev == -INF: break
            path.append(st)
        return path
    def proj(s, t, st):  # rank-1 statistics of every pool entry against the current roots (columns at their fitted constants)
        W, K = s.W[t], len(st.trees); ix = [s.eix.get(e, -1) for e in st.trees]
        if K and min(ix) >= 0: PF, A, fz = W.G[:, ix], W.G[np.ix_(ix, ix)], W.xy[ix]  # constant-free pool roots: Gram lookups
        else: Fc = s.cen(t, s.design(st.trees, st.v[1 + K:])[:, 1:].T); PF, A, fz = W.Pc @ Fc.T, Fc @ Fc.T, Fc @ W.tc
        Ai = np.linalg.inv(A); b = Ai @ fz; U = PF @ Ai; c = W.xy - PF @ b; d = W.gd - (U * PF).sum(1)
        return fz @ b, b, np.diag(Ai), U, c, np.where(d > 1e-8 * W.gd, d, np.nan), PF
    def nbr(s, st, beta):
        """Fast log scores of every neighbour: add a pool tree (nT), delete a pool root (Kp), swap a pool root for a pool tree (Kp x nT); best grid variant per tree."""
        t, K = st.top, len(st.trees); n0 = len(st.v) - 1 - K; R, b, ai, U, c, d, _ = s.proj(t, st); g = c * c / d
        kp = [k for k, e in enumerate(st.trees) if e in s.tix and st.trees.count(e) == 1]; bk, nk = s.bE[s.starts[[s.tix[st.trees[k]] for k in kp]]] if kp else np.zeros(0), np.array([nth(st.trees[k]) for k in kp])
        pr = lambda dK, db: gammaln(K + dK + 1) - LN2 * ((K + dK) * s.P.root + db)
        add = beta * s.pre(t, R + g, K + 1 + n0 + s.nE) + pr(1, s.bE)
        dele = beta * s.pre(t, R - b[kp] ** 2 / ai[kp], K - 1 + n0 - nk) + pr(-1, -bk)
        sw = beta * s.pre(t, R + g[:, None] - (b[kp] - U[:, kp] * (c / d)[:, None]) ** 2 / (ai[kp] + U[:, kp] ** 2 / d[:, None]), K + n0 + s.nE[:, None] - nk) + pr(0, s.bE[:, None] - bk)
        E = np.nan_to_num(np.c_[add, sw], nan=-INF); E[np.isin(s.tid, [s.tix[e] for e in st.trees if e in s.tix])] = -INF; Tm = np.maximum.reduceat(E, s.starts, 0)
        return np.r_[Tm[:, 0], np.nan_to_num(dele, nan=-INF), Tm[:, 1:].T.ravel()], beta * s.pre(t, R, K + n0) + pr(0, 0), E, kp
    def tables(s, t, rest, beta):
        """Fast scores of every single tree (s1) and pair (s2) among the T best pool trees to join the roots `rest`. -> tree ids, entry ids, s1, s2"""
        K = len(rest.trees); n0 = len(rest.v) - 1 - K; R, b, ai, U, c, d, PF = s.proj(t, rest)
        e1 = np.nan_to_num(beta * s.pre(t, R + c * c / d, K + 1 + n0 + s.nE) - LN2 * s.bE, nan=-INF); e1[np.isin(s.tid, [s.tix[e] for e in rest.trees if e in s.tix])] = -INF
        m1 = np.maximum.reduceat(e1, s.starts); Tt = np.sort(np.argsort(-m1)[:s.T]); Tt = Tt[np.isfinite(m1[Tt])]; en = np.array([s.starts[j] + np.argmax(e1[s.starts[j]:s.ends[j]]) for j in Tt], int)
        C = s.W[t].G[np.ix_(en, en)] - U[en] @ PF[en].T; dg, cc = d[en], c[en]; den = np.outer(dg, dg) - C * C
        Ex = (np.outer(cc * cc, dg) + np.outer(dg, cc * cc) - 2 * np.outer(cc, cc) * C) / den; nb = s.nE[en][:, None] + s.nE[en], s.bE[en][:, None] + s.bE[en]
        s2 = beta * s.pre(t, R + Ex, K + 2 + n0 + nb[0]) - LN2 * nb[1] + lgamma(K + 3) - LN2 * (K + 2) * s.P.root; s2[~(den > 1e-6 * np.outer(dg, dg)) | np.tri(len(en), dtype=bool)] = -INF
        return Tt, en, m1[Tt] + lgamma(K + 2) - LN2 * (K + 1) * s.P.root, np.nan_to_num(s2, nan=-INF)
    def informed(s, ch):  # locally informed add / delete / swap over the pool (Barker weights of the fast scores)
        st, be = ch.st, ch.beta; nb, cur, E, kp = s.nbr(st, be); lw = -np.logaddexp(0, cur - nb); nT, Kp = len(s.pt), len(kp)
        if not np.isfinite(lw).any(): return
        i = sample(ch.rng, lw); j, col, out = (i, 0, None) if i < nT else (None, 0, kp[i - nT]) if i < nT + Kp else ((i - nT - Kp) % nT, 1 + (i - nT - Kp) // nT, kp[(i - nT - Kp) // nT])
        new = [x for k, x in enumerate(st.items()) if k != out]
        if j is not None: new.append((s.pt[j], s.pth[s.starts[j] + int(np.argmax(E[s.starts[j]:s.ends[j], col]))]))
        st2 = s.state(st.top, new)
        if st2.lev == -INF: return
        nb2, cur2, _, kp2 = s.nbr(st2, be); lw2 = -np.logaddexp(0, cur2 - nb2); jo = s.tix[st.trees[out]] if out is not None else None
        r2 = [st2.trees[k] for k in kp2].index(s.pt[j]) if j is not None else None; i2 = jo if j is None else nT + r2 if out is None else nT + len(kp2) + r2 * nT + jo
        ch.mh(st2, lw2[i2] - logsumexp(lw2) - lw[i] + logsumexp(lw))
    def block(s, ch):  # replace 2 pool roots by a pair, 1 by a pair (the root chosen ~ its size), or 2 by 1, drawn from the fast pair / single table given the other roots
        st = ch.st; r, z = [(2, 2), (1, 2), (2, 1)][ch.rng.integers(3)]; kp = lambda x: [k for k, e in enumerate(x.trees) if e in s.tix and x.trees.count(e) == 1]; P = kp(st)
        lc = lambda x, ks: log(len(nodes(x.trees[ks[0]])) / sum(len(nodes(x.trees[k])) for k in kp(x))) if len(ks) == 1 else -log(comb(len(kp(x)), 2))  # log prob of choosing these roots
        if len(P) < r: return
        out = [P[sample(ch.rng, np.log([len(nodes(st.trees[k])) for k in P]))]] if r == 1 else list(ch.rng.choice(P, 2, replace=False)); rest = s.state(st.top, [x for k, x in enumerate(st.items()) if k not in out])
        if rest.lev == -INF: return
        Tt, en, s1, s2 = s.tables(st.top, rest, ch.beta); pos = {int(j): a for a, j in enumerate(Tt)}; old = sorted(pos.get(s.tix[st.trees[k]], -1) for k in out)
        lq = lambda a: s1[a[0]] - logsumexp(s1) if len(a) == 1 else s2[a[0], a[1]] - logsumexp(s2); tab = s1 if z == 1 else s2.ravel()
        if old[0] < 0 or not np.isfinite(tab).any(): return
        i = sample(ch.rng, tab); new = [i] if z == 1 else sorted(divmod(i, len(Tt))); st2 = s.state(st.top, rest.items() + [(s.pt[Tt[a]], s.pth[en[a]]) for a in new])
        if st2.lev > -INF: ch.mh(st2, lq(old) - lq(new) + lc(st2, [st2.trees.index(s.pt[Tt[a]]) for a in new]) - lc(st, out))
    def dec(s, i, t):  # index into top t's screen tables (singles, then pairs) -> (top, items)
        Tt, en, _, _ = s.I[t]; return t, [(s.pt[Tt[a]], s.pth[en[a]]) for a in ([i] if i < len(Tt) else divmod(i - len(Tt), len(Tt)))]
    def wrap(s, ch):  # wrap / unwrap the output in the exp node (top), or any node of a root in a unary node (U, or c * . / c + . with a free constant)
        st, rng = ch.st, ch.rng; K = len(st.trees); k, up = int(rng.integers(K + 1)), rng.random() < .5; W = [*U, "sc", "sh"]
        if k == K: return ch.mh(s.state(1 - st.top, st.items()), 0.) if up != st.top and 1 - st.top in s.tops else None
        e = st.trees[k]; un = lambda e: [q for q in nodes(e) if sub(e, q)[0] in U or free(sub(e, q))]; Q = nodes(e) if up else un(e)
        if not Q: return
        q = Q[rng.integers(len(Q))]; e2 = canon(sub(e, q, (W[rng.integers(len(W))], sub(e, q)) if up else sub(e, q)[1])); lo, hi = (e, e2) if up else (e2, e)
        lw = log(sum(canon(sub(lo, q, (u, sub(lo, q)))) == hi for q in nodes(lo) for u in W) / len(nodes(lo)) / len(W)); lu = log(sum(canon(sub(hi, q, sub(hi, q)[1])) == lo for q in un(hi)) / len(un(hi)))
        st2 = s.state(st.top, [x if j != k else (e2, None) for j, x in enumerate(st.items())]); ch.mh(st2, log(st2.trees.count(e2) / st.trees.count(e)) + (lu - lw if up else lw - lu))

# ---------------- deep move (notes/deep_search.md): one label ~ sqrt(fast posterior ratio); the MH ratio sums the weights of every label building the state, both ways
NMAX, KMAX, DREP, NODE, SUB, UN, ONE = 14, 8, 3, 4.4, 100, list(U), ("1",)  # node cap per root, root cap, levels a label may replace, ~bits per node (weights), rows for the fast scores
def frz(e, it):  # attach the fitted free constants as floats: a frozen tree evaluates with th = None; rationals stay
    if free(e): c = float(next(it)); return (e[0], frz(e[1], it), c)
    return (e[0], *[frz(c, it) if isinstance(c, tuple) else c for c in e[1:]])
def split(e):  # frozen tree -> (canonical free tree, its constants in ev order)
    if e[0] in ("x", "1"): return e, ()
    if e[0] in ("sc", "sh"): t, th = split(e[1]); return ((e[0], t), (e[2],) + th) if isinstance(e[2], float) else ((e[0], t, e[2]), th)
    a = [split(c) for c in e[1:]]; a = sorted(a, key=lambda x: repr(x[0])) if e[0] in COMM else a; return (e[0], *[t for t, _ in a]), tuple(c for _, th in a for c in th)
def nfl(e): return sum(isinstance(c, float) for c in e[1:]) + sum(nfl(c) for c in kids(e))
def up(e, q, V, X):  # rows: value of the frozen tree e with the subtree at path q replaced by each row of V
    if not q: return V
    a = [up(c, q[1:], V, X) if i == q[0] else ev(c, X, None) for i, c in enumerate(e[1:], 1) if isinstance(c, tuple)]
    return (float(e[2]) * a[0] if e[0] == "sc" else float(e[2]) + a[0]) if e[0] in ("sc", "sh") else U[e[0]](a[0]) if e[0] in U else B[e[0]](*a)
def grow(s, v, T0):
    """Contexts around frozen subtree s (column v): u(s), u(a(s)), u(a(u'(s))), a(s) (a: +1, -1, 1 - .), c + s, u(c + s), exp / sin / cos(c s) (c on a grid), s op x_j, s + c t."""
    S = [(s, v, 0, 0)]; un = lambda C, us=UN: [((u, t), U[u](w), c, n + 1) for t, w, c, n in C for u in us]; A1 = un(S); r, md, lo = np.ptp(v) + 1e-12, np.median(np.abs(v)) + 1e-12, v.min()
    fx = [(e, w2, 0, n + a) for t, w, _, n in S + A1 for e, w2, a in ((("sh", t, Fraction(1)), w + 1, 1), (("sh", t, Fraction(-1)), w - 1, 1), (("sub", ONE, t), 1 - w, 2))]
    sh = [(("sh", s, float(c)), v + c, 1, 1) for c in [k * md for k in (.01, .03, .1, .3, 1, 3, 10)] + [-k * lo for k in (.3, .6, .9, .97) if lo > 0]]
    sc = lambda cs: [(("sc", s, float(c)), c * v, 1, 1) for c in cs]; rate = [g * k / r for g in (1, -1) for k in (.25, .5, 1, 2, 4, 8)]; freq = np.arange(.5, 8.01, .5) * np.pi / r
    bi = [(e, B[o](*((v, w) if e[1] is s else (w, v))), 0, 1 + n) for t, w, n in T0 if t[0] == "x" and t != s for o in B for e in [(o, s, t)] + [(o, t, s)] * (o not in COMM)]
    lin = [(("add", s, ("sc", t, float(c))), v + c * w, 1, 2 + n) for t, w, n in T0 if t != s for c in md / (np.median(np.abs(w)) + 1e-12) * np.array([-3, -1, -.3, -.1, .1, .3, 1, 3.])]
    C = A1 + fx[:3] + un(A1 + fx[3:]) + sh + un(sh, [u for u in UN if u not in ("exp", "neg")]) + un(sc(rate), [u for u in UN if u == "exp"]) + un(sc(freq), [u for u in UN if u in ("sin", "cos")]) + bi + lin
    return C, np.array([c[1] for c in C], float).reshape(len(C), len(v)), np.array([c[2] for c in C], int), np.array([c[3] for c in C], int)
def prep(m, t, F):  # projection onto [1, rows of F] in the working space of top t, on the <= SUB data rows used by the fast scores
    ix, sw, wm, tc, zz = m.fs[t]; Fc = (F - (F @ wm)[..., None]) * sw; Q = np.linalg.qr(Fc.T)[0] if len(F) else np.zeros((len(ix), 0)); r = tc - Q @ (Q.T @ tc); return Q, r, zz - r @ r
def dfast(m, t, pr, C, d):  # fast log evidence (top t's working response, SUB rows) of a + b . F + b' * (each row of C); C = None: a + b . F alone; pr = prep(m, t, F)
    ix, sw, wm, tc, zz = m.fs[t]; Q, r, R0 = pr; sc = m.W[t].zz / zz
    if C is None: return m.pre(t, sc * R0, d)
    Cc = (C - (C @ wm)[..., None]) * sw; Cp = Cc - (Cc @ Q) @ Q.T; n2 = (Cp ** 2).sum(1)
    return np.nan_to_num(m.pre(t, sc * (R0 + np.where(n2 > 1e-8 * (Cc ** 2).sum(1), (Cp @ r) ** 2 / n2, np.nan)), d), nan=-INF)
OPI = {o: i for i, o in enumerate([*BITS, "x", "1"])}
def table(m, st):
    """Labels (root k / -1 new, path, subtree / None = delete), fast `gain`, size `pen`: top <= DREP levels of a subtree -> context around a sub-subtree; add leaf / context / clone."""
    if "fs" not in m.__dict__:  # the data rows used by the fast scores; memo of grow()
        ix = np.linspace(0, m.N - 1, min(m.N, SUB)).astype(int); m.Xs, m.fs, m.gm, m.tb = m.X[ix], {}, {}, {}
        for t_, W in m.W.items(): sw = W.sw[ix]; wm = sw ** 2 / (sw ** 2).sum(); r = W.tc[ix] / sw if m.H is None else m.zl[ix]; tc = (r - r @ wm) * sw; m.fs[t_] = (ix, sw, wm, tc, tc @ tc)
    if st in m.tb: return m.tb[st]
    t, K, X = st.top, len(st.trees), m.Xs; it = st.items(); fz = [frz(e, iter(th)) for e, th in it]; nt = [len(th) for _, th in it]; n0 = sum(nt); F = np.array([ev(e, X, None) for e in fz]).reshape(K, len(X))
    T0 = [(("x", j), X[:, j], 1) for j in range(m.p)]; T0 += [((u, a), U[u](w), 2) for u in UN for a, w, _ in T0]; pr = {k: prep(m, t, np.delete(F, k, 0)) for k in range(K)} | {-1: prep(m, t, F)}
    blocks, lev, nn, ks, pen, nc, op = [], [], [], [], [], [], []; M = m.max_gb * 2 ** 30; nC = 9 * len(T0) + 500; E = 8 * len(X) * nC  # contexts per grow(), bytes of its array
    by = 250 * nC * (m.p + sum(len([r for r in nodes(sub(e, q)) if len(r) <= DREP]) for e in fz for q in nodes(e))); sum(T.by for T in m.tb.values()) + by > M / 2 and m.tb.clear()  # by: bytes of this table, planned before any allocation; the table cache is bounded in bytes
    if by + 4 * E > M / 16: return None  # too large for the memory limit: no deep proposal at this state
    def add(k, q, G_, c0, n_old, n_new, extra=()):  # G_ = grow(...): contexts placed at path q of root k (k = -1: a new root); c0: constants of the rest of the root; extra: one more (subtree, column)
        C, V, cn, nd = G_
        if extra: C, V, cn, nd = C + [extra], np.r_[V, extra[1][None]], np.r_[cn, 0], np.r_[nd, 0]
        V = up(fz[k], q, V, X) if k >= 0 else V; ok = np.isfinite(V).all(1) & (np.abs(V).max(1, initial=0) < 1e12); ix = np.flatnonzero(ok); n = n_new + nd[ix]; c = c0 + cn[ix]
        blocks.append((k, q, [c[0] for c in C], ix)); nn.append(n); ks.append(np.full(len(ix), k)); nc.append(c); op.append([OPI[C[i][0][0]] for i in ix] if not q else np.full(len(ix), OPI[fz[k][0]])); pen.append(LN2 * NODE * (n - n_old))
        lev.append(np.where((n <= NMAX) & (k >= 0 or K < KMAX), dfast(m, t, pr[k], V[ix], K + (k < 0) + n0 - (nt[k] if k >= 0 else 0) + c), -INF))
    def gr(s):
        if s not in m.gm: len(m.gm) > min(300, M / 8 / E) and m.gm.clear(); m.gm[s] = grow(s, ev(s, X, None), T0)  # memo bounded in bytes
        return m.gm[s]
    for k, e in enumerate(fz):
        for q in nodes(e):
            s = sub(e, q)
            for r in [r for r in nodes(s) if len(r) <= DREP]:
                s2 = sub(s, r); add(k, q, gr(s2), nt[k] - nfl(s) + nfl(s2), len(nodes(e)), len(nodes(e)) - len(nodes(s)) + len(nodes(s2)), (s2, ev(s2, X, None)) if r else ())
        if nt[k] and (V := variants(st.trees[k], X)):
            add(-1, (), ([(frz(st.trees[k], iter(th)),) for _, th in V], np.array([v for v, _ in V]), np.full(len(V), nt[k]), np.full(len(V), len(nodes(e)) - 1)), 0, 0, 1)
        blocks.append((k, (), [None], [0])); nn.append([0]); ks.append([k]); nc.append([0]); op.append([-1]); lev.append([dfast(m, t, pr[k], None, K - 1 + n0 - nt[k])]); pen.append([-LN2 * NODE * len(nodes(e))])
    for a, w, _ in T0[:m.p]: add(-1, (), gr(a), 0, 0, 1, (a, w))
    cat = np.concatenate; m.tb[st] = NS(by=by, gain=cat(lev) - dfast(m, t, pr[-1], None, K + n0), pen=cat(pen), blocks=blocks, off=np.cumsum([0] + [len(b[3]) for b in blocks]), nn=cat(nn), k=cat(ks), nc=cat(nc), op=cat(op), it=it, fz=fz); return m.tb[st]
def lw(T, beta): return (beta * T.gain - T.pen) / 2  # locally balanced: sqrt of the (fast, tempered) posterior ratio
def build(T, i):  # items of the state that label i of table T proposes
    b = int(np.searchsorted(T.off, i, "right")) - 1; k, q, C, ix = T.blocks[b]; c = C[ix[i - T.off[b]]]
    return [x for j, x in enumerate(T.it) if j != k] + ([split(sub(T.fz[k], q, c) if k >= 0 else c)] if c else [])
def qto(st, T, tgt, beta):  # log prob that the deep proposal at st gives tgt: sum over every label that builds it (found by root, size, constants, top node; then built)
    a, b = Counter(st.trees), Counter(tgt.trees); rem, new = list((a - b).elements()), list((b - a).elements()); w = lw(T, beta)
    if len(rem) > 1 or len(new) > 1 or not rem + new or st.top != tgt.top: return -INF
    ok = np.isin(T.k, [k for k, e in enumerate(st.trees) if e in rem] or [-1]) & np.isfinite(w) & ((T.nn == len(nodes(new[0]))) & (T.nc == nth(new[0])) & (T.op == OPI[new[0][0]]) if new else T.nn == 0)
    idx = [i for i in np.flatnonzero(ok) if sorted(e for e, _ in build(T, i)) == sorted(tgt.trees)]; return logsumexp(w[idx]) - logsumexp(w) if idx else -INF
def deep(s, ch):  # the reverse table is only built when the forward part of the MH ratio could accept (log q(y -> x) <= 0)
    x, b = ch.st, ch.beta; T = table(s, x); y = T and s.state(x.top, build(T, sample(ch.rng, lw(T, b)))); lu = log(ch.rng.random())
    if not T or y.lev == -INF or y is x: return
    a = b * (y.lev - x.lev) + y.lpr - x.lpr - qto(x, T, y, b)
    if lu < a and (Ty := table(s, y)) and lu < a + qto(y, Ty, x, b): ch.st = y; ch.acc[ch.mv] = ch.acc.get(ch.mv, 0) + 1
Model.deep = deep
class Chain:
    def __init__(s, st, beta, seed): s.st, s.beta, s.rng, s.acc, s.mv = st, beta, np.random.default_rng(seed), {}, None
    def mh(s, st2, lq):
        ok = np.log(s.rng.random()) < s.beta * (st2.lev - s.st.lev) + st2.lpr - s.st.lpr + lq; s.acc[s.mv] = s.acc.get(s.mv, 0) + (ok and st2 is not s.st)
        if ok: s.st = st2
def run(m, chains=4, betas=(1., .4), sweeps=40, steps=None, seed=0, mv=MOVES, stop=None, warm=None, **kw):
    """Chains on a new pool (build(**kw)) -> cold traces. Even chains start at the best of the screen, the greedy path (p > 12) and `warm`, odd ones empty (p > 12: at the end of the path).
    stop = M: end once all chains' modal states of the last M sweeps agree and none improved (truncates the chain, not the prior)."""
    p = m.p; steps = steps or (5 if p <= 4 else 10); m.build(**kw); names, pm = list(mv), np.array(list(mv.values())) / sum(mv.values()); path = m.greedy(min(m.N // 4, 80)) if p > 12 and not warm else []; lp = lambda s: s.lp
    start = [max([m.best, *path] + [warm] * bool(warm), key=lp), path[-1] if path and not stop else m.state(0, [])]; L = [[Chain(start[c % 2], b, (seed, c, i)) for i, b in enumerate(betas)] for c in range(chains)]; tr, hb = [[] for _ in L], [-INF]
    for it in range(sweeps):
        for c, l in enumerate(L):
            for ch in l:
                for _ in range(steps): ch.mv = names[ch.rng.choice(len(names), p=pm)]; time.time() < m.t_end and getattr(m, ch.mv)(ch)
            for i in range(len(l) - 1):
                if np.log(l[0].rng.random()) < (l[i].beta - l[i + 1].beta) * (l[i + 1].st.lev - l[i].st.lev): l[i].st, l[i + 1].st = l[i + 1].st, l[i].st
            tr[c].append(l[0].st)
        hb.append(max([hb[-1]] + [t[-1].lp for t in tr]))
        if time.time() > m.t_end or stop and it + 1 >= stop and hb[-1] == hb[-stop] and len({max(t[-stop:], key=t[-stop:].count) for t in tr}) == 1: break  # t_end: wall-clock stop (truncates the chain)
    m.acc = {k: sum(l[0].acc.get(k, 0) for l in L) for k in mv}; m.sweeps = len(tr[0]); return tr

# ---------------- peel (notes/synthesis.md)
"""Every node is a linear regression.  mu = Z beta + b ctx(g),  g = a + sum_j b_j phi_j(x): given the rest Z and the context (the path from a root to a node), g is a sparse regression of a working response
  t = g0 + (y - mu0) / ctx'(g0),  weights w_y ctx'(g0)^2.   Pilot mu0 = the data (t = ctx^-1(y): the operations on the path are undone) or the current fit (local; also where ctx has no inverse); then the fit itself, twice.
  peel: contexts grown from the empty one (undo inv, sqrt, sq, exp; multiply by u(x_j)^+-1); local: the contexts are the nodes of the current equation. Proposals only: every state is scored by model.py."""
C1 = lambda e, c: ("sc", e, float(c)); has = lambda c, *o: c[0] in o
INV = dict(inv=lambda t: 1 / t, sqrt=lambda t: t * t, sq=np.sqrt, exp=np.log, cube=np.cbrt, neg=lambda t: -t, ln=np.exp); POS = ("sqrt", "sq", "exp"); GROW = ("inv", "sqrt", "sq", "exp", "ln")
def simple(X, vs, N, P, single=False, extra=()):  # trees (free constants frozen at grid values), columns, bits
    p = X.shape[1]; x = [("x", j) for j in vs]; r = np.ptp(X, 0) + 1e-12; pr = [] if single else [(a, b) for a in x for b in x if a != b]
    E = x + [(u, a) for u in U if u != "neg" for a in x]
    if not single: E += [("mul", a, b) for a, b in pr if a < b] + [("div", a, b) for a, b in pr] + [("mul", ("sq", b), a) for a, b in pr] + [(o, a, b) for o in ("add", "sub") for a, b in pr if a < b] + [(u, C1(a, k * np.pi / r[a[1]])) for a in x for u in ("sin", "cos") for k in np.arange(.5, 6.1, .5)] + [("exp", C1(a, s * k / r[a[1]])) for a in x for s in (1, -1) for k in (.5, 1, 2, 4, 8)]
    if len(vs) <= 6 and not single: E += [(u, g) for a, b in pr for u in ("ln", "exp", "sin", "cos", "sqrt", "sq") for g in (("div", a, b), *([("mul", a, b)] if a < b else []))]
    E = list(dict.fromkeys(E + list(extra))); V = np.array([ev(e, X, None) for e in E]); ok = np.isfinite(V).all(1) & (np.ptp(V, 1) > 1e-9 * (1 + np.abs(V).max(1))) & (np.abs(V).max(1) < 1e9)
    E = [e for e, o in zip(E, ok) if o]; return E, V[ok], np.array([bits([(z := split(e))[0]], p, P.w, P) + len(z[1]) * np.log2(N) / 2 for e in E])
def path(e, q):  # the context of node q of the frozen tree e: [(op, other argument or constant, its side)], outermost first
    if not q: return ()
    i = q[0]; o = e[0]; return ((o,) if o in U else (o, e[2], 0) if o in ("sc", "sh") else (o, e[3 - i], i - 1),) + path(e[i], q[1:])
def wrap(ctx, e):  # put e (None: the constant 1) into the context
    for o, *f in reversed(ctx): e = (o, e) if not f else (o, e, f[0]) if o in ("sc", "sh") else ((f[0] if o == "mul" else ("inv", f[0])) if e is None else (o, e, f[0]) if f[1] == 0 else (o, f[0], e))
    return e
def total(T, a):  # sum of b * tree as one tree scaled to its first coefficient -> tree, scale
    e, b1 = T[0]
    for f, b in T[1:]: r = b / b1; e = ("add", e, f) if abs(r - 1) < .1 else ("sub", e, f) if abs(r + 1) < .1 else ("add", e, C1(f, r))
    return (("sh", e, float(a / b1)) if a else e), b1
def ginv(M):  # np.linalg.pinv(M) of a small Gram matrix, the same operations without its wrapper (1 x 1: the reciprocal, 0 for 0)
    if len(M) == 1 and 1e-100 < M[0, 0] < 1e100: return 1 / M  # (outside this range LAPACK rescales the matrix and rounds differently)
    u, d, vt = np.linalg.svd(M, full_matrices=False); big = d > 1e-15 * d.max(); d = np.divide(1, d, where=big, out=d); d[~big] = 0; return vt.T @ (d[:, None] * u.T)
def rows(W, C):  # (W * C).sum(1) for few columns, column by column: the same sums in the same order, without the slow reduction over a short axis
    b = W[:, 0] * C[:, 0]
    for j in range(1, W.shape[1]): b += W[:, j] * C[:, j]
    return b
class Peel:
    def __init__(s, m, vs, rows=1000, single=False, extra=()):
        s.m, s.vs = m, list(vs); ix = np.linspace(0, m.N - 1, min(m.N, rows)).astype(int); s.X, s.y, s.N, s.n = m.X[ix], m.yl[ix], m.N, len(ix); s.E, s.V, s.pr = simple(s.X, s.vs, s.N, m.P, single, extra); s.V2 = None if single else s.V ** 2; s.L = log(m.N) / 2; s.tab, s.gs, s.cm, s.memo, s.one = {}, {}, {}, {}, np.ones(s.n)
        s.w = {"normal": lambda: s.one, "lognormal": lambda: 1 / s.y ** 2, "poisson": lambda: 1 / np.maximum(s.y, 1)}[m.noise](); s.sw, s.tot, s.sm = np.sqrt(s.w), (s.w * s.y ** 2).sum(), model.Model(s.X, s.y, m.noise)
        I = [i for i, e in enumerate(() if single else s.E) if has(e, "x") or e[0] in U and has(e[1], "x")]; T = [(o, s.E[i], s.V[i] ** (1 if o == "mul" else -1), LN2 * (s.pr[i] + s.m.P.bits[o])) for i in I for o in ("mul", "div") if not (o == "div" and has(s.E[i], "inv", "exp"))]
        s.f = [t for t in T if np.isfinite(t[2]).all()]; s.fv, s.fc = np.array([t[2] for t in s.f]), np.array([t[3] for t in s.f])
    def at(s, mu):  # square roots of the weights at the fit mu (the noise model's variance function; normal: 1)
        return s.one if s.m.noise == "normal" else 1 / np.sqrt(np.maximum(mu, .5)) if s.m.noise == "poisson" else 1 / np.maximum(mu, .05 * np.median(s.y))
    def wy(s, mu):  # the working data at the fit mu: mu + (score / weight); lognormal errors are linear in ln y, not in y
        if s.m.noise != "lognormal" or mu is None: return s.y
        k = np.maximum(mu, .05 * np.median(s.y)); return k * (1 + np.log(s.y / k))
    def col(s, e):
        if e not in s.memo: s.memo[e] = ev(e, s.X, None)
        return s.memo[e]
    def cost(s, R, low=None): return s.N / 2 * np.log(np.maximum(R, 1e-9 * s.tot if low is None else low))  # - log evidence up to a constant; the noise scale is estimated also for counts, whose Poisson scale is too small when they are over-dispersed (proposals only)
    def table(s, r, F, Q, sw):  # r ~ rest (projected out) + F f (a + b phi): cost of the best phi for every further factor f
        H = s.fv * F * sw; k = Q.shape[1]; H1 = H - (H @ Q) @ Q.T; R = r @ r; a = s.V @ (H * r).T; P = (s.V @ (H[:, :, None] * Q[None]).transpose(1, 0, 2).reshape(s.n, -1)).reshape(len(s.E), len(H), k); q = s.V2 @ (H * H).T; d = q - (P ** 2).sum(2)
        x = s.V @ (H * H1).T; ff = (H1 * H1).sum(1); fr = H1 @ r; det = d * ff - x * x; g0 = np.where(d > 1e-7 * q, a * a / d, 0); g1 = np.where(det > 1e-7 * q * ff, (a * a * ff - 2 * a * x * fr + d * fr * fr) / det, 0)
        return np.nan_to_num(np.minimum(s.cost(R - g0) + s.L, s.cost(R - g1) + 2 * s.L + 6 * LN2) + LN2 * s.pr[:, None], nan=INF).min(0) + s.fc
    def solve(s, t, sw, F, Q, kmax=6, near=None):  # best subset of {F, F phi_j} given the rest: adds, then swaps -> [(index, b)]; near = such a subset: -> [(extra cost, the subset with one term swapped)], the 2 best swaps per term
        A = np.empty((1 + len(s.V), s.n)); A[0] = F; np.multiply(s.V, F, out=A[1:]); A *= sw; r = t * sw; n0 = (A * A).sum(1); big = ~(n0 < 1e200); A[big], n0[big] = 0, 0; q = Q.shape[1] > 0  # (nothing to project out: the same numbers without the two passes)
        if q: A -= (A @ Q) @ Q.T; r = r - Q @ (Q.T @ r)
        n2, c, R = (A * A).sum(1) if q else n0, A @ r, r @ r; pen = LN2 * np.r_[6., s.pr] + s.L; ok = n2 > 1e-7 * n0; G, S, top, best, low, memo = {}, [], [], s.cost(R, 1e-9 * R), 1e-9 * R, {}
        def add(S):  # cost of S + the best i (kept per ordered S: the swaps ask for the same sets again)
            if (k := tuple(S)) not in memo: memo[k] = add1(S)
            return memo[k]
        def add1(S):
            d, u, R0 = n2, c, R
            if S: [G.setdefault(i, A @ A[i]) for i in S if i not in G]; C = np.array([G[i] for i in S]).T; J = ginv(C[S]); W = C @ J; d, u, R0 = n2 - rows(W, C), c - W @ c[S], R - c[S] @ J @ c[S]
            v = np.where(ok & (d > 1e-7 * n2), s.cost(R0 - u * u / np.maximum(d, 1e-300), low) + pen, INF); v[S] = INF; i = int(np.argmin(v)); return (v[i] + pen[S].sum(), S + [i]) if near is None else [(v[j] + pen[S].sum(), S + [int(j)]) for j in np.argsort(v)[:3]]
        fit = lambda S: list(zip(S, np.linalg.lstsq(A[S].T, r, rcond=None)[0])) if S else []
        if near: S = [i for i, _ in near]; c0 = add(S[:-1])[0][0]; return [(v - c0, fit(S2)) for k in range(len(S)) for v, S2 in add(S[:k] + S[k + 1:]) if np.isfinite(v) and set(S2) != set(S)]
        while len(S) < kmax:
            v, S2 = add(S); i = 0
            while len(S2) > 1 and i < len(S2):
                v3, S3 = add(S2[:i] + S2[i + 1:]); i += 1
                if v3 < v - 1e-6: v, S2, i = v3, S3, 0
            if v > best + 20: break  # terms that pay only together: the path goes on through sizes that do not pay yet
            S = S2
            if v < best: top, best = S, v
        S = top
        return fit(S)
    def fwd(s, ctx, g):  # the context at g, and its derivative
        h = 1e-6 * (np.abs(g) + 1e-3 * np.abs(g).mean() + 1e-12); v = np.array([g, g + h, g - h])
        for o, *f in reversed(ctx): v = U[o](v) if not f else float(f[0]) * v if o == "sc" else float(f[0]) + v if o == "sh" else B[o](*((v, s.col(f[0])) if f[1] == 0 else (s.col(f[0]), v)))
        return v[0], (v[1] - v[2]) / (2 * h)
    def back(s, ctx, t):  # the data t carried down the path (mean and weights of the hole; rows outside the range of an operation get weight 0), or None
        w = s.w
        for o, *f in ctx:
            if (w * t).sum() < 0 and o in POS: t = -t
            k = t > 0 if o in POS else t != 0 if o == "inv" else np.ones(s.n, bool)
            if o not in INV and not f or k.mean() < .7: return None
            u = np.where(k, t, 1.); c = f and (float(f[0]) if o in ("sc", "sh") else s.col(f[0])); r = f and len(f) > 1 and f[1] == 1
            inv = INV[o] if not f else dict(sc=lambda t: t / c, sh=lambda t: t - c, add=lambda t: t - c, sub=(lambda t: c - t) if r else (lambda t: t + c), mul=lambda t: t / c, div=(lambda t: c / t) if r else (lambda t: t * c), eml=lambda t: t * np.nan)[o]
            g = inv(u); h = 1e-6 * np.abs(u) + 1e-300; d = (inv(u + h) - g) / h; t, w = np.where(k, g, 0), np.where(k & (d != 0), w / d ** 2, 0)
            if not np.isfinite(t * t * w).all(): return None
        return t, np.sqrt(w)
    def entry(s, ctx, pilot, base, Z, Q0, kmax=6, it=2):  # pilot: ("data", t, sw) or ("fit", g0, b) -> the best regression at the hole, its cost in the units of y
        best, lin = None, all(has(c, "mul", "div") and c[2] == 0 for c in ctx)
        def lin_at(g, b, sw=s.sw, mu=None): v, d = s.fwd(ctx, g); return s.wy(mu) - b * v + b * d * g, sw, b * d, Q0 if sw is s.sw else np.linalg.qr((Z * sw).T)[0]
        T = (s.y, s.sw, s.fwd(ctx, s.one)[1], Q0) if lin else (pilot[1], pilot[2], s.one, Q0[:, :0]) if pilot[0] == "data" else lin_at(*pilot[1:])
        for k in range(1 + it if not lin or s.m.noise != "normal" else 1):
            if not all(np.isfinite(z).all() for z in T) or not (sol := s.solve(*T, kmax)): break
            g = np.array([s.one if i == 0 else s.V[i - 1] for i, _ in sol]).T @ [b for _, b in sol]; v, d = s.fwd(ctx, g)
            if not (np.abs(v).max() < 1e12 and np.isfinite(d).all()): break  # the bound of Model.fit: a larger column has no score, and times the weights it can overflow
            H = np.r_[Z, v[None]]; sw = T[1] if len(T[1]) and k else s.sw; A = (H * sw).T; assert np.isfinite(A).all(); be = np.linalg.lstsq(A, s.y * sw, rcond=None)[0]; mu = be @ H; r = s.sm.res(0, mu); c = base + s.cost(r @ r) + sum(s.L + LN2 * (6. if i == 0 else s.pr[i - 1]) for i, _ in sol)
            if best is None or c < best["c"]: best = dict(T=T, c=c, base=base, ctx=ctx, sol=sol, u=s.y - be[:-1] @ Z, F=be[-1] * d, r=s.y - mu + be[-1] * d * g, sw=s.at(mu))
            T = lin_at(g, be[-1], s.sw if s.m.noise == "normal" else s.at(mu), mu)
        return best
    def pilots(s, o, u, icpt, first, rest):  # rough data for the hole below o: the rest's fit taken off, as they are, and with an unknown offset (just outside the range); ln: unknown scale. The next regression, at the fit, corrects them
        P = [u] + [s.y] * bool(rest) + [s.y - s.y.min() + .1 * np.ptp(s.y), s.y - s.y.max() - .1 * np.ptp(s.y)] * bool(icpt and first and o != "ln"); return P if o != "ln" else [(v - v.mean()) / (k * v.std()) for v in P for k in (.4, 1, 2.5, -.4, -1, -2.5)]
    def rest(s, R, icpt=True): Z = np.array([s.one] * icpt + [s.col(e) for e in R]).reshape(-1, s.n); return Z, np.linalg.qr((Z * s.sw).T)[0]
    def peel(s, rest=(), icpt=True, depth=3, beam=8, wide=24):  # rest: frozen roots that stay (their coefficients free)
        Z, Q0 = s.rest(rest, icpt); seen, out, front = set(), [], [e for e in [s.entry((), None, 0., Z, Q0)] if e]
        for d in range(depth + 1):
            out += front; cand = []
            if time.time() > s.m.t_end: break
            for e in sorted(front, key=lambda e: e["c"])[:beam] if d < depth else ():
                if time.time() > s.m.t_end: break
                ctx, base = e["ctx"], e["base"]; sw = e["sw"]; Q = Q0 if s.m.noise == "normal" else np.linalg.qr((Z * sw).T)[0]; rr = e["r"] * sw; rr = rr - Q @ (Q.T @ rr); cand += [(v + base, ctx + ((*s.f[i][:2], 0),), base + s.fc[i], None) for i, v in enumerate(s.table(rr, e["F"], Q, sw))]
                for o in GROW:
                    if ctx and (ctx[-1][0], o) in (("inv", "inv"), ("sq", "sqrt"), ("sqrt", "sq"), ("exp", "ln"), ("ln", "exp")): continue
                    for u in s.pilots(o, e["u"], icpt, d == 0, len(rest)):
                        if (h := s.back(ctx + ((o,),), u)) and (n := s.entry(ctx + ((o,),), ("data", *h), base + LN2 * s.m.P.bits[o], Z, Q0)): cand.append((n["c"], n["ctx"], n["base"], n))
            front = []
            for c, ctx, base, e in sorted(cand, key=lambda e: e[0]):
                if ctx in seen or len(front) == wide or time.time() > s.m.t_end: continue
                seen.add(ctx); h = e is None and not all(len(c) > 1 for c in ctx) and s.back(ctx, s.y); e = e or ((h or h is False) and s.entry(ctx, ("data", *(h or ())), base, Z, Q0)); front += [e] if e else []
        return s.out(out, rest)
    def out(s, E, rest): E = sorted(E, key=lambda e: e["c"]); return [(e["c"], e["sol"], e["ctx"], list(rest)) for e in E] + [(e["c"] + max(v, 0), z, e["ctx"], list(rest)) for e in E[:12 * (time.time() < s.m.t_end)] for v, z in s.solve(*e["T"], near=e["sol"])]  # + the runners-up of the best: near ties are left to the exact score
    def local(s, st):  # every node of the equation, given everything else: pilots = its current value, and the data
        R, out = [frz(e, iter(th)) for e, th in st.items()], []
        for k, e in enumerate(R if st.top == 0 else ()):
            Z, Q0 = s.rest(R[:k] + R[k + 1:]); b, all_ = st.v[1 + k], bits([split(e)[0]], s.m.p, s.m.P.W0, s.m.P); u = s.y - (st.v[[0] + [1 + j for j in range(len(R)) if j != k]] @ Z)
            for q in nodes(e)[1:]:
                g, ctx = s.col(sub(e, q)), path(e, q); base = LN2 * (all_ - bits([split(sub(e, q))[0]], s.m.p, s.m.P.W0, s.m.P)); h = s.back(ctx, u / b)
                out += [(n["c"], n["sol"], ctx, R[:k] + R[k + 1:]) for pl in [("fit", g, b)] + [("data", *(h or ()))] * bool(h) if (n := s.entry(ctx, pl, base, Z, Q0))]
        return out
    def states(s, sol, ctx, rest):  # a solved regression -> candidate (top, frozen roots)
        g = [(s.E[i - 1], b) for i, b in sol if i]; a = sum(b for i, b in sol if not i); ops = [c[0] for c in ctx]; mult = all(has(c, "mul", "div") and c[2] == 0 for c in ctx); one = [wrap(ctx, None)] if a and mult and ctx else []
        if not g: return [(0, one + rest)] if mult else []
        out = [(0, [wrap(ctx, e) for e, _ in g] + one + rest)] if mult else []
        if len(g) + bool(a and ctx) > 1 or not mult: e, b = total(g, a * (ops[-1:] != ["exp"]) if ctx else 0); out += [(0, [wrap(ctx, e)] + rest)] + ([] if mult else [(0, [wrap(ctx, C1(e, b))] + rest)])
        if ops.count("exp") == 1 and ops[-1] == "exp" and not rest and all(has(c, "mul", "div") and c[2] == 0 for c in ctx[:-1]): out.append((1, [("ln", c[1]) for c in ctx[:-1]] + [e for e, _ in g]))
        return out
    def exact(s, top, R):  # exact score from the found constants
        T = sorted(map(split, R), key=lambda x: repr(x[0])); k = (top, tuple(t for t, _ in T))
        if k not in s.tab: l, v, _ = s.m.fit(top, k[1], np.array([c for _, th in T for c in th], float)) if time.time() < s.m.t_end and 1 + len(T) + sum(len(th) for _, th in T) < s.m.N else (-INF, None, None); s.tab[k] = State(top, k[1], l if np.isfinite(l) else -INF, s.m.lprior(top, k[1]), v)
        return s.tab[k]
    def guess(s, top, R):  # the exact score predicted by one Gauss-Newton step at the constants of the frozen roots R: one least squares
        k = (top, tuple(R)); C = [s.cols(e) for e in R]
        if k in s.gs: return s.gs[k]
        A = np.array([s.one] + [c[0] for c in C]); t, sw = (s.y, s.sw) if not top else s.back((("exp",),), s.y) or (s.y, None); s.gs[k] = -INF
        if sw is None or not all(np.isfinite(c).all() for c in C): return -INF
        for _ in range(3 if s.m.noise == "lognormal" and not top else 1): b = np.linalg.lstsq((A * sw).T, t * sw, rcond=None)[0]; eta = b @ A; mu = np.exp(eta) if top else eta; sw = s.at(mu); t = s.wy(mu)
        d = mu if top else s.one; J = np.array([*A, *[b[1 + i] * c for i, c in enumerate(C) for c in c[1:]]]) * d * sw
        if not np.isfinite(J).all(): return -INF
        r = (s.wy(mu) - mu) * sw; r = r - J.T @ np.linalg.lstsq(J.T, r, rcond=1e-8)[0]; T = tuple(sorted((split(e)[0] for e in R), key=repr)); s.gs[k] = s.m.lev(r @ r * s.N / s.n, len(J) - 1) + s.m.lprior(top, T); return s.gs[k]
    def cols(s, e):  # a frozen root and its derivatives in its free constants
        if e not in s.cm: t, th = split(e); h = [1e-6 * (abs(c) + 1e-3) for c in th]; v = ev(t, s.X, iter(th)); s.cm[e] = np.array([v] + [(ev(t, s.X, iter(th[:i] + (th[i] + h[i],) + th[i + 1:])) - v) / h[i] for i in range(len(th))])
        return s.cm[e]
    def clean(s, st, n=4):  # greedy: drop a root, replace a node by its child, or free a tied weight (a + b -> a + c b; a root: two roots), while the exact score rises (exact fits for the n best guesses)
        tied = lambda z: z[0] in ("add", "sub") and z[2][0] != "sc"; edit = lambda z, q: kids(z) + ([(z[0], z[1], C1(z[2], 1.))] if q and tied(z) else [])
        while True:
            R = [frz(e, iter(th)) for e, th in st.items()]; C = {(st.top, (*R[:k], *new, *R[k + 1:])) for k, e in enumerate(R) for new in [(), *[(sub(e, q, c),) for q in nodes(e) for c in edit(sub(e, q), q)], *([e[1:]] if tied(e) else [])]}
            b = max([s.exact(*c) for c in sorted(C, key=lambda c: (-s.guess(*c), repr(c)))[:n]], key=lambda s: s.lp, default=st)
            if b.lp <= st.lp + 1e-9: return st
            st = b
    def best(s, sols, st0=None, nex=60, n=20, ncl=4):  # the nex best regressions -> candidate states -> exact scores of the n best guesses -> the ncl best cleaned
        if time.time() > s.m.t_end: return st0 or s.exact(0, [])  # nothing can be scored any more
        C = {(q[0], tuple(q[1])) for _, *z in sorted(sols, key=lambda q: q[0])[:nex] for q in s.states(*z) if q[1]}
        st = {(x.top, x.trees): x for c in sorted(C, key=lambda c: (-s.guess(*c), repr(c)))[:n] for x in [s.exact(*c)] if np.isfinite(x.lp)}
        return max([st0 or s.exact(0, [])] + [s.clean(x) for x in sorted(st.values(), key=lambda x: -x.lp)[:ncl]], key=lambda x: x.lp)
    def waves(s, R, keep=12):  # new roots f sin(w z + c) or f sin(w1 z1 + w2 z2 + c) for the residual of the roots R: a periodogram over frequency grids.  z: every unary node of an input, products, ratios (two z only with <= 6 inputs); f: 1, z, 1 / z (> 6 inputs: 1 or an input)
        A = np.array([s.one] + [s.col(e) for e in R]); mu = np.linalg.lstsq((A * s.sw).T, s.y * s.sw, rcond=None)[0] @ A; sw = s.at(mu); t = s.wy(mu); Q = np.linalg.qr((A * sw).T)[0]; g = t * sw; g = (g - Q @ (Q.T @ g)) * sw
        x = [("x", j) for j in s.vs]; F = x + [(u, a) for u in U if u not in ("neg", "sin", "cos") for a in x] + [("mul", a, b) for a in x for b in x if a < b] + [("div", a, b) for a in x for b in x if a != b]; V = np.array([s.col(e) for e in F]); ok = np.isfinite(V).all(1) & (np.ptp(V, 1) > 1e-9); F, V = [e for e, o in zip(F, ok) if o], V[ok]
        fac = [(None, s.one)] + [(e, v) for e, v in zip(F, V)] + [(("inv", e), 1 / v) for e, v in zip(F, V) if e[0] not in ("div", "exp", "inv") and (np.abs(v) > 1e-9).all()]; fac = fac if len(s.vs) <= 6 else [z for z in fac if z[0] is None or z[0][0] == "x"]; W = np.array([f for _, f in fac]); k = np.linspace(0, s.n - 1, min(s.n, 300)).astype(int); n2 = ((W * sw)[:, k] ** 2).sum(1); G = (W * g)[:, k]; top = []
        span = np.ptp(V, 1); E = lambda i, n: np.exp(1j * np.outer(np.arange(1, n + 1) * np.pi / 2 / span[i], (V[i] - V[i].mean())[k]))  # the scan sees at most 300 rows, the exact fits all
        for i in range(len(F)):  # one z: spans up to 32 cycles
            P = 2 * np.abs(G @ E(i, 128).T) ** 2 / n2[:, None]; P[~np.isfinite(P)] = 0; j = np.argsort(-P, axis=None)[:keep]; top += [(P.flat[q], q // 128, ((i, (q % 128 + 1) * np.pi / 2 / span[i]),)) for q in j]
        if len(s.vs) <= 6:  # two z: up to 8 cycles each, either sign; f: 1 or an input
            Es = [E(i, 32) for i in range(len(F))]; H = np.concatenate([e for e in Es] + [e.conj() for e in Es])
            for q in [j for j, (e, _) in enumerate(fac) if e is None or e[0] == "x"]:
                for i in range(len(F) - 1):
                    if time.time() > s.m.t_end: break
                    P = np.zeros((32, len(H))); a = Es[i] * G[q]
                    for l in (0, 32 * len(F)): c = slice(l + 32 * (i + 1), l + 32 * len(F)); P[:, c] = 2 * np.abs(a @ H[c].T) ** 2 / n2[q]  # every pair once
                    P[~np.isfinite(P)] = 0
                    for b in np.argpartition(-P, 3, axis=None)[:3]: a, c = divmod(int(b), P.shape[1]); l, m = divmod(c, 32); top.append((P.flat[b], q, ((i, (a + 1) * np.pi / 2 / span[i]), (l % len(F), (m + 1) * np.pi / 2 / span[l % len(F)] * (1 if l < len(F) else -1)))))
        out, seen, r = {}, set(), t * sw - Q @ (Q.T @ (t * sw))
        for _, q, z in sorted(top, key=lambda z: -z[0]):
            if len(seen) == keep: break
            if (k := (q, tuple(i for i, _ in z))) in seen: continue
            seen.add(k); e = C1(F[z[0][0]], z[0][1])
            if len(z) > 1: e = ("add" if z[1][1] > 0 else "sub", e, C1(F[z[1][0]], abs(z[1][1])))
            a = ev(e, s.X, None); B = np.array([np.sin(a), np.cos(a)]) * fac[q][1] * sw; B = B - (B @ Q) @ Q.T; b = np.linalg.lstsq(B.T, r, rcond=None)[0]; wr = lambda h: h if fac[q][0] is None else ("mul", h, fac[q][0]) if fac[q][0][0] != "inv" else ("div", h, fac[q][0][1])
            for h in (("sin", ("sh", e, float(np.arctan2(b[1], b[0])))), ("sin", e), ("cos", e)): out[wr(h)] = 0
        return list(out)
    def pursue(s, rounds=5):  # inputs, then wave after wave while the exact score rises.  The result depends on the inputs alone: the second peel of a fit takes it, and the states scored on the way, from m.waved
        if (k := tuple(s.vs)) in (W := s.m.__dict__.setdefault("waved", {})): s.tab.update(W[k][1]); return W[k][0]
        old = set(s.tab); st = s.best([], s.exact(0, [("x", j) for j in s.vs]) if len(s.vs) < s.N / 4 else None)
        for _ in range(rounds):
            if time.time() > s.m.t_end: break
            R = [frz(e, iter(th)) for e, th in st.items()]; C = [x for x in (s.exact(0, R + [w]) for w in s.waves(R)) if np.isfinite(x.lp)]
            new = max([st] + [s.clean(x) for x in sorted(C, key=lambda x: -x.lp)[:3]], key=lambda x: x.lp)
            if new.lp <= st.lp + 1e-6: break
            st = new
        W[k] = st, {q: x for q, x in s.tab.items() if q not in old}; return st
    def climb(s, st, rounds=4):  # residual moves on the current equation: a new root or each root given the others, and every node given everything else
        for _ in range(rounds):
            R = [frz(e, iter(th)) for e, th in st.items()] if st.top == 0 else []; new = s.best(s.local(st), st)
            for k in [k for k, e in enumerate(R) if e[0] != "x"] + [len(R)] * bool(R): new = s.best(s.peel(R[:k] + R[k + 1:], depth=2, beam=5), new)
            if new.lp <= st.lp + 1e-6 or time.time() > s.m.t_end: return max(st, new, key=lambda x: x.lp)
            st = new
        return st
def pairs(X, r, p, n=40, chunk=500):  # one pass over all products and ratios of two inputs against the residual r (centred, unit) -> the n best (gain in nats - price, i, j)
    N = len(X); I = 1 / X if np.abs(X).min() > 1e-3 else None; out = []; r = r.astype(np.float32); X = X.astype(np.float32); I = I is not None and I.astype(np.float32)
    for op, W in (("mul", X), ("div", I)):
        for c in range(0, p if W is not False else 0, chunk):
            A = X[:, c:c + chunk]; m = A.T @ W / N; v = (A * A).T @ (W * W) / N - m * m; g = (A * r[:, None]).T @ W; q = -N / 2 * np.log1p(-np.minimum(g * g / np.maximum(N * v, 1e-6 * N * m * m + 1e-30), .999999))
            k = np.argpartition(-q.ravel(), min(2 * n, q.size - 1))[:2 * n]; out += [(float(q.flat[a]), op, c + int(a // p), int(a % p)) for a in k if c + a // p != a % p]
    return sorted(out, reverse=True)[:2 * n]
def pick(m, st, big, cap=14):
    """p > 12: which inputs matter. Forward paths over {x_j, u(x_j)} and all pairs of the p inputs, for y, for its undone forms and for the residual of the current equation; also through steps that do not pay yet -> at most cap inputs, and the best pairs met (terms for the list)"""
    pool = {}
    def path(t, sw, C, steps):
        V = big.V * sw; o = sw / np.linalg.norm(sw); n2 = (V * V).sum(1) - (V @ o) ** 2; out = []
        for _ in range(steps):
            A = np.array(C) * sw; r = t * sw; r = r - A.T @ np.linalg.lstsq(A.T, r, rcond=None)[0]; r = r / (np.linalg.norm(r) + 1e-300); q = -m.N / 2 * np.log1p(-np.minimum((V @ r) ** 2 / np.maximum(n2, 1e-300), .999999)) - LN2 * big.pr
            P = [(a - LN2 * (bits([("mul", ("x", 0), ("x", 1))], m.p, m.w, m.P)), (o, ("x", i), ("x", j))) for a, o, i, j in pairs(big.X, r, m.p)]; pool.update((canon(e), 0) for _, e in P[:20]); P = P[:4]; T = sorted([(q[i], big.E[i]) for i in np.argsort(-q)[:3]] + P, key=lambda z: -z[0]); C = C + [big.col(T[0][1])]; out += T
        return out
    R = [frz(e, iter(th)) for e, th in st.items()] if st.top == 0 else []; T = path(big.y, big.sw, [big.one], 5) + (path(big.y, big.sw, [big.one] + [big.col(e) for e in R], 5) if R else [])
    for ctx, Z, h in [((), big.rest([]), None), ((), big.rest(R), None)] + [(((o,),), big.rest([]), h) for o in GROW[:4] if (h := big.back(((o,),), big.y))]:
        T += path(*h, [big.one], 2) if h else []; e = big.entry(ctx, h and ("data", *h), 0., *Z); T += [(1e6 - k, big.E[i - 1]) for k, (i, _) in enumerate(e["sol"]) if i] if e else []
    return sorted(list(dict.fromkeys(j for _, e in sorted(T + [(1e5, e) for e in st.trees], key=lambda z: (-z[0], repr(z[1]))) for j in sorted(xv(e))))[:cap]), list(pool)
def xv(e): return {e[1]} if e[0] == "x" else set().union(*map(xv, kids(e)))
def peel(m, st, rounds=5, few=6):
    """-> the best state reached from st, and every state scored on the way. The inputs: all (p <= 12) or those picked; then the few of the best states, with the longer list"""
    big, tab, done = m.p > 12 and Peel(m, range(m.p), single=True), {}, set()
    for r in range(rounds):
        new = st
        for k in (0, 1):
            use = dict.fromkeys(j for x in [new, *sorted(tab.values(), key=lambda x: -x.lp)[:20]] for e in x.trees for j in sorted(xv(e))); vs, extra = (sorted(list(use)[:few]), ()) if k else pick(m, st, big) if big else (range(m.p), ()); vs = tuple(vs)
            if time.time() > m.t_end or not vs: continue
            P = Peel(m, vs, extra=extra); P.tab = tab
            S = [new]  # every pilot's answer is improved, not only the best of them: the way to the truth can start at the second best
            if vs not in done: done.add(vs); S = [max(new, P.pursue(), key=lambda x: x.lp)] + [P.best(P.peel(**a)) for a in (dict(rest=[("x", j) for j in vs]), {}, dict(icpt=False))]
            new = max([P.climb(x) for x in dict.fromkeys(S)], key=lambda x: x.lp)
        if new.lp <= st.lp + 1e-6: break
        st = new
    return max(st, new, key=lambda x: x.lp), tab

LIN, M_STOP, T_BF, NTOP = -.5, 10, 3., 30  # shallow grammar level; stop after M sweeps of agreement; run the full chains when a deeper state beats the shallow MAP by T nats (BF ~ 20); best peel states kept
def shallow(e): return e[0] == "x" or e[0] == "mul" and e[1][0] == e[2][0] == "x"
class Linear(Model):
    """linear_only: y = a + X_S b + e, normal noise. Prior: k = |S| ~ 1 / ((k + 1)(k + 2)) on 0..p, then which k inputs, uniformly; it sums to 1. k < p: score as in model.py (g = N).
    k = p, every input: b ~ N(0, lam s2 I) on the standardised inputs, lam averaged over 6 signal / noise ratios, at most 1 (unit information); this also fits p >= N. One equation, one score.
    With few inputs and very clean data it may keep every input; use the default model there."""
    exp = False
    def __init__(s, X, y, noise="normal", w=SHARE, prior={}): super().__init__(X, y, noise, w, prior); assert noise == "normal"; k = 0, tuple(sorted((("x", j) for j in range(s.p)), key=repr)); s.cache[k] = s.score(*k)
    def icept(s, st): return st  # not defined for this prior
    def size(s, k): return np.where((k >= 0) & (k <= s.p), log((s.p + 2) / (s.p + 1)) - np.log((k + 1.) * (k + 2.)) - gammaln(s.p + 1.) + gammaln(k + 1.) + gammaln(np.maximum(s.p - k, 0) + 1.), -INF)
    def lprior(s, top, trees): assert not top and all(e[0] == "x" for e in trees); return float(s.size(np.int64(len(trees))))
    def fit(s, top, trees, th0, tol=1e-9):
        if len(set(trees)) < s.p or len(trees) > s.p: return super().fit(top, trees, th0, tol)
        Z = s.X[:, [e[1] for e in trees]]; mu, sd = Z.mean(0), Z.std(0); sd = np.where(sd > 0, sd, 1.); Z = (Z - mu) / sd; Q, d, _ = np.linalg.svd(Z, full_matrices=False); d = d * d; q = Q.T @ (s.y - s.y.mean()); rest = max(s.zz - q @ q, 0.)  # rest: outside the span of the inputs
        lam = np.minimum(np.array([.1, .3, 1, 3, 10, 30]) * (s.N - 1) / max(d.sum(), 1e-300), 1.)[:, None]; w = 1 / (1 + lam * d); l = np.log(w).sum(1) / 2 - (s.N - 1) / 2 * np.log(((w * q * q).sum(1) + rest) / s.zz)
        b = Z.T @ (Q @ (np.exp(l - logsumexp(l)) @ (lam * w) * q)) / sd; return float(s.c0 + logsumexp(l) - log(6)), np.r_[s.y.mean() - mu @ b, b], None
    def nbr(s, st, beta):  # the fast scores, their price per root replaced by the size prior
        nb, cur, E, kp = super().nbr(st, beta); K, c = len(st.trees), s.bE[0]; assert np.ptp(s.bE) == 0
        h = lambda dK: s.size(K + dK) - gammaln(K + dK + 1.) + LN2 * ((K + dK) * s.P.root + dK * c) if K + dK >= 0 else 0.
        return nb + np.repeat([h(1) if K + 1 < s.p else -INF, h(-1), h(0)], [len(s.pt), len(kp), len(nb) - len(s.pt) - len(kp)]), cur + h(0), E, kp  # every input: scored at the start
def dense(m):  # "many small effects", the hypothesis beside the graphs under the noise model of m: every input with a small normal coefficient (state k = p of class Linear) on y, or on ln y for lognormal noise (top = 1). -> State: v = intercept, coefficients in the order of its trees; lev = log evidence of y
    ln = m.noise == "lognormal"; s = next(iter(Linear(m.X, m.z).cache.values())); return State(int(ln), s.trees, s.lev - ln * m.z.sum(), 0., s.v)
def fast(X, y, noise="normal", chains=4, seed=0, budget=INF, max_gb=8, linear_only=False, w=SHARE, prior={}, back=None, **kw):
    """back: a background (background.py) that whitens the model before the search.  (1) shallow chains: inputs (p <= 12: and their products), early stop; (2) peel from their best state; (3) a state better by T_BF nats with a deeper root -> chains with every move on a pool over its inputs that
    holds the roots peel found, then peel once more. budget: wall-clock seconds. w: prior share of plain inputs among the roots; prior: any other entry of model.PRIOR (class Prior). linear_only: stage 1 over linear equations only (class Linear). -> model, traces"""
    m = (Linear if linear_only else Model)(X, y, noise, w, prior); back and back(m); m.t_end, m.budget, m.max_gb = time.time() + budget, budget, max_gb; big, lp = m.p > 12, lambda s: s.lp; best = lambda: max(m.cache.values(), key=lp)
    tr = run(m, chains, (1.,), seed=seed, mv=dict(informed=1.), stop=M_STOP, vs=() if big else None, level=-1 if big or linear_only else LIN); m.sweeps_shallow, m.sweeps, b = m.sweeps, 0, best(); s0 = b.lp
    def go(st):  # kept: the NTOP best states and, as they may all have a pole on the box, the best one that is proven finite
        st, tab = peel(m, st); T = sorted((x for x in tab.values() if np.isfinite(x.lp)), key=lp)[::-1]; new = m.adopt(st); m.adopt(next((x for x in T if m.finite([x])), st)); t = m.late()
        for x in T[:NTOP]: time.time() < t and m.adopt(x)  # best first, while there is time
        return new
    t0 = time.time(); st = b if linear_only else go(b); m.trace = [s0, st.lp, round(time.time() - t0, 1)]; m.expanded = st.lp > s0 + T_BF and (st.top or not all(map(shallow, st.trees)))
    if m.expanded and time.time() < m.t_end:
        T = sorted((x for x in m.cache.values() if np.isfinite(x.lp)), key=lp)[-NTOP:]; m.extra = [z for x in T for z in x.items()]
        tr = run(m, chains, seed=seed, stop=M_STOP, warm=st, vs=sorted(set().union(*[xv(e) for x in T[-3:] for e in x.trees])) if big else None, **kw); m.trace += [best().lp]; m.trace += [go(best()).lp]
    assert all((x.lpr == (q := m.lprior(*k)) or abs(x.lpr - q) < 1e-9) and (x.top, x.trees) == k for k, x in m.cache.items()), "a scored state without its prior"  # answer, logZ and mass are taken from these
    sh = [x for x in m.cache.values() if np.isfinite(x.lp)]; dp = [x.lp for x in sh if x.top or not all(map(shallow, x.trees))]; m.deep_mass = float(np.exp(logsumexp(dp) - logsumexp([x.lp for x in sh]))) if dp else 0.; return m, tr
