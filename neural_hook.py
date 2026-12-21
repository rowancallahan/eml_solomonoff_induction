"""Plugs the net (neural_net.py) into graph_eml.fast. The target is untouched: the net only (seed) picks states that are then scored exactly, (pool) forces trees into the proposal pool,
(small) replaces v2's depth-2 library by the depth-1 one (p <= 4; use with pool), (tilt) adds a FIXED weight per pool tree to the informed proposal, used by the forward and the reverse move alike. VARIANT = arch:mode[+mode..], e.g. deepcorr:seed+pool."""
import numpy as np, functools
import graph_eml as G, neural_net as NN
from prior_data import TAU, S, points, ren, NOISES
NTOP, BEAM, TLT = 40, 3, .5
net = functools.lru_cache(None)(lambda a: NN.load(f"nets/{a}.npz"))

def slots(m, r, first=()):  # <= 4 inputs for the net: `first`, then the inputs most dependent on r (max |corr| over x, x^2, ln |x|, sin x)
    X = m.X; z = lambda v: (v - v.mean(0)) / (v.std(0) + 1e-12); q = np.max([np.abs(z(f(X)).T @ z(r)) for f in (lambda x: x, np.square, lambda x: np.log(np.abs(x) + 1e-3), np.sin)], 0) / len(r)
    return list(dict.fromkeys([*first, *np.argsort(-q)]))[:S]

def ask(name, X, y, noise, vs, n=NTOP):  # -> [(tree over the real inputs, log q)], log odds of the exp top
    if name == "none": return [], 0.  # control: the same code path without the net
    P, g = points(X[:, vs], y); g = np.r_[g, [noise == k for k in NOISES]].astype("f4"); C = NN.bank(P[None]) if "corr" in name else np.zeros((1, 1)); lo, tl, _ = NN.apply(name.split("_")[0], net(name)[1], P[None], C, g[None])
    f = lo[0] - G.logsumexp(lo[0]); return [(G.canon(ren(NN.SH[NN.VS[i]], dict(enumerate(np.array(vs)[list(TAU[NN.VT[i]])].tolist())))), float(f[i])) for i in np.argsort(-f)[:n]], float(tl[0])

class Hook:
    def __init__(s, var): s.name, mode = var.split(":"); s.mode = mode.split("+"); s.level = 1 if "small" in s.mode else None
    def propose(s, m, b):  # ask on y (inputs of the shallow MAP first) and on the residual of the shallow MAP
        K = len(b.trees); eta = m.design(b.trees, b.v[1 + K:]) @ b.v[:1 + K]; r = m.y - (np.exp(eta) if b.top else eta); w = np.abs(b.v[1:1 + K]) * m.design(b.trees, b.v[1 + K:])[:, 1:].std(0)
        s.A, s.tl = ask(s.name, m.X, m.y, m.noise, slots(m, r if K else m.y, [j for k in np.argsort(-w) for j in sorted(G.xvars(b.trees[k]))])); s.B = ask(s.name, m.X, r, "normal", slots(m, r))[0] if K and r.std() > 1e-9 * m.y.std() else []
        if "tilt" in s.mode: [m.q.__setitem__(e, max(m.q.get(e, 0), TLT * np.clip(l + np.log(1e4), 0, 8))) for e, l in s.A + s.B]  # build() turns it into one weight per pool tree
        if {"pool", "small"} & set(s.mode): m.extra = list(dict.fromkeys(e for e, _ in s.A + s.B))
    def seed(s, m, b):
        if "seed" not in s.mode: return
        rep = lambda e: e if G.nth(e) else m.rep.get(G.fkey(G.ev(e, m.Pf, None)), e); A, B = (list(dict.fromkeys(rep(e) for e, _ in L)) for L in (s.A, s.B)); add = lambda st, L: [m.state(st.top, st.items() + [(e, None)]) for e in L if e not in st.trees]
        beam = [m.state(t, []) for t in m.tops] + [b]
        for d in range(3):  # beam search on exact scores over the net's roots
            new = [x for i, st in enumerate(beam) for x in add(st, A[:NTOP >> d] + (B[:NTOP >> d] if st.top == 0 and len(st.trees) else []))]; beam = sorted({id(x): x for x in new + beam if np.isfinite(x.lp)}.values(), key=lambda x: -x.lp)[:BEAM]

def fast(X, y, noise, seed, var): return G.fast(X, y, noise, seed=seed, hook=Hook(var))
