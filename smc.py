"""FAILED its marks (precision, notes/final_stage.md): an experiment, not part of the package.
Tempered sequential Monte Carlo from the prior to the posterior of model.py (notes/final_stage.md).  Target at temperature b: prior(G) x evidence(G)^b, b = 0 .. 1, over the graphs that are states, roots of at most CAP nodes.
Gives weighted equations and log Z, the sum of exp(lp) over ALL these graphs, so an equation nobody found has a probability too: exp(lp) / Z.  Search results enter only through the pool of the moves, never as particles."""
import numpy as np, infer
from math import log, lgamma
from scipy.special import logsumexp
from final_stage import Final, draw, lq, CAP
MV = dict(prior=.5, informed=.3, block=.1, wrap=.1)
class Smc(Final):
    allow = None  # a set of graphs: only these are states (test against the exact sum)
    def state(s, top, items):
        st = super().state(top, items); return st if s.allow is None or (st.top, st.trees) in s.allow else infer.State(st.top, st.trees, -np.inf, st.lpr, None)
def start(m, rng):  # a graph from the generator and its log weight prior / generator; a failed draw has weight 0
    K, top = int(rng.geometric(.5)) - 1, int(rng.random() < .2); T = [draw(rng, m.p, [CAP]) for _ in range(K)]
    if None in T: return m.state(0, []), -np.inf
    st = m.state(top, [(t, None) for t in T]); q = -(K + 1) * log(2) + log(.2 if top else .8) + lgamma(K + 1) - sum(lgamma(T.count(t) + 1) for t in set(T)) + sum(lq(t, m.p) for t in T)
    return st, st.lpr - q if st.lev > -np.inf else -np.inf
def resample(rng, w): return np.searchsorted(np.cumsum(w) / w.sum(), (rng.random() + np.arange(len(w))) / len(w), side="right").clip(0, len(w) - 1)
def smc(m, M=1000, steps=5, ess=.9, seed=0, mv=MV):  # m: built (m.build())
    rng = np.random.default_rng(seed); S, w = zip(*[start(m, rng) for _ in range(M)]); S, w, b, logZ, B = list(S), np.array(w), 0., 0., [0.]; names, pm = list(mv), np.array(list(mv.values())) / sum(mv.values())
    while True:
        logZ += logsumexp(w) - log(M); S = [S[i] for i in resample(rng, np.exp(w - w.max()))]; C = [infer.Chain(st, b, int(rng.integers(2 ** 62))) for st in S]
        for ch in C:
            for ch.mv in rng.choice(names, steps, p=pm): getattr(m, ch.mv)(ch)
        S = [ch.st for ch in C]; assert all(st.lev > -np.inf for st in S)
        if b == 1: return S, logZ, B
        l = np.array([st.lev for st in S]); f = lambda d: (lambda v: v.sum() ** 2 / (v * v).sum() / M)(np.exp(d * (l - l.max()))); lo, hi = 0., 1 - b
        if f(hi) < ess:
            for _ in range(40): mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) > ess else (lo, mid)
            hi = lo
        w = hi * l; b = 1. if hi == 1 - b else b + hi; B.append(b)
