"""FAILED its marks (notes/final_stage.md): an experiment, not part of the package.
Final stage: a plain Metropolis-Hastings run on the exact target of model.py after the search.  import with the package (model.py, infer.py) on sys.path.
Search gives starting points and pool trees only.  Every step: with 90% one of the moves of infer.py, with 10% `prior`: add a root drawn from the prior / delete a root / replace one by a draw / switch the top.
Each move keeps the target by its own ratio, so their mixture does too.  Every graph whose roots have at most CAP nodes can be reached from every other one: delete root by root, switch, add.
A graph that search never scored has a probability as well: exp(lp) / Z, Z = (sum of exp(lp) over the graphs search found) / (share of the visits spent on them)."""
import numpy as np, infer, model
from math import log, gcd, pi
from fractions import Fraction
CAP, MV = 60, {k: .9 * v / sum(infer.MOVES.values()) for k, v in infer.MOVES.items()} | dict(prior=.1)
W = dict(x=.5) | {"1": .25} | {o: 2. ** -b for o, b in model.BITS.items()}; OPS, PW = list(W), np.array(list(W.values())) / sum(W.values()); LW = dict(zip(OPS, np.log(PW)))  # one node: the prices of the prior without the pointer
def draw(rng, p, left):  # a tree from the prior; None: more than CAP nodes, or a fraction that is not reduced (counts as a rejected step, so q below needs no normaliser)
    o = OPS[rng.choice(len(OPS), p=PW)]; left[0] -= 1
    if left[0] < 0: return None
    if o in ("x", "1"): return ("x", int(rng.integers(p))) if o == "x" else ("1",)
    a = [draw(rng, p, left) for _ in range(1 + (o in model.B))]
    if None in a: return None
    if o in ("sc", "sh") and rng.random() < .25: n, d = rng.zipf(2) - 1, rng.zipf(2); return (o, a[0], Fraction(int(n if rng.random() < .5 else -n), int(d))) if n and gcd(int(n), int(d)) == 1 else None
    return model.canon((o, *a))
def lq(e, p):  # log probability that draw gives the canonical tree e
    if len(model.nodes(e)) > CAP: return -np.inf
    def f(e):
        if e[0] in ("x", "1"): return LW[e[0]] - log(p) * (e[0] == "x")
        c = 0. if e[0] not in ("sc", "sh") else log(.75) if len(e) == 2 else log(.125) - 2 * log((abs(e[2].numerator) + 1) * e[2].denominator * pi ** 2 / 6)
        return LW[e[0]] + c + log(2) * (e[0] in model.COMM and e[1] != e[2]) + sum(map(f, model.kids(e)))
    return f(e)
class Final(infer.Model):
    def build(s, *a, **k):  # the library knows eml(x_i, x_j) only as exp(x_i) - ln(x_j), 9.7 bits dearer, and `state` then refuses the cheap form; here the cheaper one represents the class, as the definition says
        super().build(*a, **k)
        for e in [("eml", ("x", i), ("x", j)) for i in range(s.p) for j in range(s.p) if (s.X[:, j] > 0).all()] if s.p <= 12 else []:
            h = infer.fkey(infer.ev(e, s.Pf, None)); s.rep |= {h: e} if h in s.rep and infer.bits([e], s.p) < infer.bits([s.rep[h]], s.p) else {}
    def prior(s, ch):
        st, rng = ch.st, ch.rng; K, it, n = len(st.trees), st.items(), st.trees.count; z = rng.integers(4); s.log = getattr(s, "log", [])
        if z == 3: return ch.mh(s.state(1 - st.top, it), 0.)
        if z and not K: return
        k = rng.integers(K) if z else None; t = draw(rng, s.p, [CAP]) if z != 1 else None
        if z != 1 and t is None: return
        new = s.state(st.top, [x for j, x in enumerate(it) if j != k] + ([(t, None)] if z != 1 else [])); m = new.trees.count; r = 0.
        if z != 1: r += log(m(t) / len(new.trees)) - lq(t, s.p)      # adding: chance to pick t again for the way back / chance to draw it
        if z: r += lq(st.trees[k], s.p) - log(n(st.trees[k]) / K)    # removing: the reverse
        ch.mh(new, r); s.log.append((z, t, ch.st is new and new is not st))
def final(X, y, found, chains=8, sweeps=400, steps=5, seed=0, mv=MV, betas=(1.,), ntop=30, **kw):  # found: states of the search, best first; even chains start at the best one, odd ones at the empty graph
    m = Final(X, y); m.extra = [z for st in found[:ntop] for z in st.items()]; w = m.state(found[0].top, found[0].items()); return m, infer.run(m, chains, betas, sweeps, steps, seed, mv, warm=w, **kw)
