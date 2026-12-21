"""Deep-search moves for the single graph model v2 (graph_eml.py): extra MH kernels on the SAME posterior, plus the diagnosis harness.
usage: python deep_moves.py diag [names...] > results/deep_diag.jsonl      truth vs sampler MAP under the v2 score (score or search problem?)
       python deep_moves.py bench [names...] > results/deep_bench.jsonl    recovery with the deep moves switched on
       python deep_moves.py dbcheck                                        detailed balance of every deep move vs exact enumeration (asserts)
notes/deep_search.md."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, functools, numpy as np
from scipy.special import logsumexp
from collections import Counter
from types import SimpleNamespace as NS
from fractions import Fraction as Fr
import graph_eml as G, bench_classic as BC
x1, x2, x3, ONE = ("x", 0), ("x", 1), ("x", 2), ("1",)
# true structures as v2 states: name -> [(top, [(canonical tree, start constants)])]; the best-scoring alternative is "the truth"
VC = ("sub", ONE, ("sq", ("div", x2, x3))); EXPD = ("exp", ("div", x1, x2))
TRUTH = {
    "relativistic m0/sqrt(1-v^2/c^2)": [(0, [(("div", x1, ("sqrt", VC)), ())]), (1, [(("ln", x1), ()), (("ln", VC), ())]),
                                         (0, [(("div", ("mul", x1, x3), ("sqrt", ("sub", ("sq", x3), ("sq", x2)))), ())])],
    "Planck nu^3/(exp(nu/T) - 1)": [(0, [(("div", ("cube", x1), ("sh", EXPD, Fr(-1))), ())]), (0, [(("div", ("cube", x1), ("sh", EXPD)), (-1.,))]), (0, [(("div", ("cube", x1), ("sub", EXPD, ONE)), ())])],
    "Bateman 5(exp(-0.2 t) - exp(-1.5 t))": [(0, [(("exp", ("sc", x1)), (-.2,)), (("exp", ("sc", x1)), (-1.5,))]), (0, [(("sub", ("exp", ("sc", x1)), ("exp", ("sc", x1))), (-.2, -1.5))])],
    "competitive inhib. 2 S/(0.5(1 + I/0.3) + S)": [(0, [(("div", x1, ("add", ("sc", x2), ("sh", x1))), (1 / .6, .5))])],
    "Haldane 2 S/(0.5 + S + S^2/3)": [(0, [(("div", x1, ("add", ("sc", ("sq", x1)), ("sh", x1))), (1 / 3, .5))]), (0, [(("div", x1, ("mul", ("sh", x1), ("sh", x1))), (.634, 2.366))])],
    "damped exp(-0.3 t) cos(2 t)": [(0, [(("mul", ("cos", ("sc", x1)), ("exp", ("sc", x1))), (2., -.3))])],
    "distance sqrt(x^2 + y^2)": [(0, [(("sqrt", ("add", ("sq", x1), ("sq", x2))), ())])],
}
# ---------------------------------------------------------------- deep moves: MH kernels on graph_eml's exact target (fast scores only shape the proposals)
NMAX, DREP, UN, NODE = 14, 3, list(G.U), 4.4  # node cap per root, context depth one move may replace, unaries used by contexts, ~bits per node (proposal weights)
def frz(e, it):  # attach the fitted free constants as floats: a frozen tree evaluates with th = None; rationals (Fraction) stay as they are
    if G.free(e): c = float(next(it)); return (e[0], frz(e[1], it), c)
    return (e[0], *[frz(c, it) if isinstance(c, tuple) else c for c in e[1:]])
def split(e):  # frozen tree -> (canonical free tree, its constants in ev order)
    if e[0] in ("x", "1"): return e, ()
    if e[0] in ("sc", "sh"): t, th = split(e[1]); return ((e[0], t), (e[2],) + th) if isinstance(e[2], float) else ((e[0], t, e[2]), th)
    a = [split(c) for c in e[1:]]; a = sorted(a, key=lambda x: repr(x[0])) if e[0] in G.COMM else a
    return (e[0], *[t for t, _ in a]), tuple(c for _, th in a for c in th)
def nfl(e): return sum(isinstance(c, float) for c in e[1:]) + sum(nfl(c) for c in G.kids(e))
def up(e, q, V, X):  # rows: value of the frozen tree e with the subtree at path q replaced by each row of V
    if not q: return V
    a = [up(c, q[1:], V, X) if i == q[0] else G.ev(c, X, None) for i, c in enumerate(e[1:], 1) if isinstance(c, tuple)]
    return (float(e[2]) * a[0] if e[0] == "sc" else float(e[2]) + a[0]) if e[0] in ("sc", "sh") else G.U[e[0]](a[0]) if e[0] in G.U else G.B[e[0]](*a)
def grow(s, X, T0):
    """Contexts around a frozen subtree s -> [(new subtree, column, new free constants, new nodes)]:  u(s), u(a(s)), u(a(u'(s))), a(s) with u, u' unary and
    a in {+1, -1, 1 - .} (compose with unary / inverse / sqrt of a difference);  (c + s), u(c + s), u(c * s) with c from v2's 1-D grid scan (variants);
    s op x_j, x_j op s, and s + c * t for a shallow t (rational-function denominators grow one term at a time)."""
    v = G.ev(s, X, None); un = lambda C: [((u, t), G.U[u](w), 0, n + 1) for t, w, _, n in C for u in UN]; A1 = un([(s, v, 0, 0)])
    fx = [(e, w, 0, n + 1) for t, v_, _, n in [(s, v, 0, 0)] + A1 for e, w in ((("sh", t, Fr(1)), v_ + 1), (("sh", t, Fr(-1)), v_ - 1))] + [(("sub", ONE, t), 1 - v_, 0, n + 2) for t, v_, _, n in [(s, v, 0, 0)] + A1]
    fr = lambda e, n: [(frz(e, iter(th)), w, 1, n) for w, th in G.variants(e, X)]
    bi = [(e, G.B[e[0]](*((v, w) if e[1] is s else (w, v))), 0, 1 + n) for t, w, n in T0 if t[0] == "x" and t != s for o in G.B for e in [(o, s, t)] + [(o, t, s)] * (o not in G.COMM)]
    lin = [(("add", s, ("sc", t, c)), v + c * w, 1, 2 + n) for t, w, n in T0 if t != s for c in np.median(np.abs(v)) / np.median(np.abs(w)) * np.array([-3, -1, -.3, -.1, .1, .3, 1, 3.])]
    return (A1 + [fx[0], fx[1], fx[-len(A1) - 1]] + un(A1 + fx) + fr(("sh", s), 1) + [c for u in UN for a in ("sc",) * (u in ("exp", "sin", "cos")) + ("sh",) * (u not in ("exp", "neg")) for c in fr((u, (a, s)), 2)]
            + bi + lin)
def fast(m, t, F, C, d):
    """Fast log evidence (working response of top t) of the mean a + b . (rows of F) + b' * (one row of C), per row of C;  C = None: of F alone."""
    W = m.W[t]; Q = np.linalg.qr(m.cen(t, F).T)[0] if len(F) else np.zeros((m.N, 0)); r = W.tc - Q @ (Q.T @ W.tc)
    if C is None: return m.pre(t, W.zz - r @ r, d)
    Cc = m.cen(t, C); Cp = Cc - (Cc @ Q) @ Q.T; n2 = (Cp ** 2).sum(1)
    return np.nan_to_num(m.pre(t, W.zz - r @ r + np.where(n2 > 1e-8 * (Cc ** 2).sum(1), (Cp @ r) ** 2 / n2, np.nan), d), nan=-G.INF)
@functools.lru_cache(maxsize=32)
def table(m, st, beta):
    """Every neighbour of st under the deep move, as labels (root k or -1, path, new subtree or None) with log weights lw = (fast score gain) / 2 (locally balanced):
    swap: root k with the top <= DREP levels of any subtree replaced by a context (grow) around one of its sub-subtrees, or by that sub-subtree (wrap / unwrap / swap);
    add:  a new root = a leaf, a context around a leaf, or a clone of a root with free constants at another grid value (sum of exponentials);   delete: any root."""
    t, K, X = st.top, len(st.trees), m.X; it = st.items(); fz = [frz(e, iter(th)) for e, th in it]; nt = [len(th) for _, th in it]; n0 = sum(nt); F = np.array([G.ev(e, X, None) for e in fz]).reshape(K, m.N)
    T0 = [(("x", j), X[:, j], 1) for j in range(m.p)]; T0 += [((u, a), G.U[u](w), 2) for u in UN for a, w, _ in T0]; lab, lev, nn, ks = [], [], [], []
    def add(k, q, C, d0, n_old, n_new):  # C: [(subtree, column, new constants, new nodes)] placed at path q of root k (k = -1: a new root)
        V = np.array([c[1] for c in C], float).reshape(len(C), m.N); V = up(fz[k], q, V, X) if k >= 0 else V; ok = np.isfinite(V).all(1) & (np.abs(V).max(1, initial=0) < 1e12)
        n = n_new + np.array([c[3] for c in C], int)[ok]; lab.extend((k, q, c[0]) for c, o in zip(C, ok) if o); nn.append(n); ks.append(np.full(ok.sum(), k))
        lev.append(np.where(n <= NMAX, beta * fast(m, t, np.delete(F, k, 0) if k >= 0 else F, V[ok], d0 + np.array([c[2] for c in C])[ok]) - G.LN2 * NODE * (n - n_old), -G.INF))
    for k, e in enumerate(fz):
        for q in G.nodes(e):
            s = G.sub(e, q)
            for r in [r for r in G.nodes(s) if len(r) <= DREP]:
                s2 = G.sub(s, r); add(k, q, grow(s2, X, T0) + [(s2, G.ev(s2, X, None), 0, 0)] * bool(r), K + n0 - nfl(s) + nfl(s2), len(G.nodes(e)), len(G.nodes(e)) - len(G.nodes(s)) + len(G.nodes(s2)))
        if nt[k]: add(-1, (), [(frz(st.trees[k], iter(th)), v, nt[k], len(G.nodes(e)) - 1) for v, th in G.variants(st.trees[k], X)], K + 1 + n0, 0, 1)
        lab.append((k, (), None)); nn.append([0]); ks.append([k]); lev.append([beta * fast(m, t, np.delete(F, k, 0), None, K - 1 + n0 - nt[k]) + G.LN2 * NODE * len(G.nodes(e))])
    for a, w, _ in T0[:m.p]: add(-1, (), [(a, w, 0, 0)] + grow(a, X, T0), K + 1 + n0, 0, 1)
    lw = (np.concatenate(lev) - beta * fast(m, t, F, None, K + n0)) / 2
    return NS(lw=lw, Z=logsumexp(lw), lab=lab, nn=np.concatenate(nn), k=np.concatenate(ks), it=it, fz=fz)
def build(T, i):  # items of the state that label i of table T proposes
    k, q, c = T.lab[i]; return [x for j, x in enumerate(T.it) if j != k] + ([split(G.sub(T.fz[k], q, c) if k >= 0 else c)] if c else [])
def qto(st, T, tgt):  # log prob that the deep proposal at st gives tgt: sum over every label that builds it (found by root and node count, then built)
    a, b = Counter(st.trees), Counter(tgt.trees); rem, new = list((a - b).elements()), list((b - a).elements())
    if len(rem) > 1 or len(new) > 1 or not rem + new or st.top != tgt.top: return -G.INF
    ok = np.isin(T.k, [k for k, e in enumerate(st.trees) if e in rem] or [-1]) & (T.nn == (len(G.nodes(new[0])) if new else 0)) & np.isfinite(T.lw)
    idx = [i for i in np.flatnonzero(ok) if sorted(e for e, _ in build(T, i)) == sorted(tgt.trees)]; return logsumexp(T.lw[idx]) - T.Z if idx else -G.INF
def deep(m, ch):  # informed wrap / unwrap / swap of a context, add / delete / clone of a root: sample a label, MH with the summed forward and reverse probabilities
    st = ch.st; T = table(m, st, ch.beta); st2 = m.state(st.top, build(T, G.sample(ch.rng, T.lw)))
    if st2.lev == -G.INF or st2 is st: return
    lu = np.log(ch.rng.random()); a = ch.beta * (st2.lev - st.lev) + st2.lpr - st.lpr - qto(st, T, st2)  # the reverse table is built only if the move can still be accepted
    if lu < a and lu < a + qto(st2, table(m, st2, ch.beta), st): ch.st = st2; ch.acc[ch.mv] = ch.acc.get(ch.mv, 0) + 1
PW = dict(sq=2., cube=3., sqrt=.5, inv=-1.)
def factors(e, p=1.):  # product tree -> [(atom, power)]
    o = e[0]; return factors(e[1], p) + factors(e[2], p if o == "mul" else -p) if o in ("mul", "div") else factors(e[1], p * PW[o]) if o in PW else [(e, p)]
def product(fs):  # [(atom, power)] -> one product tree (None if a power has no node)
    pw = lambda a, p: {1.: a, 2.: ("sq", a), 3.: ("cube", a), .5: ("sqrt", a)}.get(p); num, den = [pw(a, p) for a, p in fs if p > 0], [pw(a, -p) for a, p in fs if p < 0]
    mul = lambda L: functools.reduce(lambda a, b: ("mul", a, b), L)
    return None if None in num + den or not fs else ("div", mul(num), mul(den)) if num and den else mul(num) if num else ("inv", mul(den))
def partner(m, st):
    """The same function in the other form (deterministic):  exp(a + sum_k b_k ln A_k), every b_k within .15 of a power in +-{1/2, 1, 2, 3}  <->  a + b prod_k A_k^p_k."""
    it = st.items(); fz = [frz(e, iter(th)) for e, th in it]; K = len(fz); b = st.v[1:1 + K] if K else []
    if st.top and K and all(e[0] == "ln" for e in fz):
        pw = [min((-3., -2., -1., -.5, .5, 1., 2., 3.), key=lambda p: abs(p - x)) for x in b]; r = product(sorted(zip([e[1] for e in fz], pw), key=repr)) if max(abs(np.array(pw) - b)) < .15 else None
        return m.state(0, [split(r)]) if r else None
    if not st.top and K == 1 and 1 in m.tops:
        d = {}
        for a, p in factors(fz[0]): d[a] = d.get(a, 0) + p
        return m.state(1, [split(("ln", a)) for a, p in d.items() if p]) if any(d.values()) else None
def factor(m, ch):  # log form <-> product form: a deterministic pairing of states, proposed only when it maps back (ratio 1)
    y = partner(m, ch.st)
    if y is not None and y.lev > -G.INF and partner(m, y) is ch.st: ch.mh(y, 0.)
G.Model.deep, G.Model.factor = deep, factor; MOVES = {**G.MOVES, "deep": .25, "factor": .05}
def emit(row): print(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)
def key(st): return ("exp: " if st.top else "") + " + ".join(G.show(e) for e in st.trees)
def truth(m, name):
    for top, items in TRUTH[name]: assert all(G.canon(e) == e and G.nth(e) == len(th) for e, th in items), items
    return max((m.state(top, items) for top, items in TRUTH[name]), key=lambda s: s.lp)
def recovered(m, st, Xg, fg, tol=1e-6):  # bench_unified.check's criterion
    K = len(st.trees); M2 = G.Model(Xg, fg); _, v, _ = M2.fit(st.top, st.trees, st.v[1 + K:], tol=1e-15)
    if v is None: return False
    eta = M2.design(st.trees, v[1 + K:]) @ v[:1 + K]; mu = np.exp(eta) if st.top else eta; sc = np.abs(v[1:1 + K]) * M2.design(st.trees, v[1 + K:])[:, 1:].std(0) / np.std(np.log(fg) if st.top else fg)
    return bool(np.isfinite(mu).all() and np.abs(mu - fg).max() < tol * np.abs(fg).max() and (K == 0 or sc.min() > 1e-6 and sc.max() < 1e3) and np.all(np.abs(v[1 + K:]) > 1e-8))

def job(a):
    mode, name, lvl, seed = a; X, y, Xg, fg = BC.data(name, lvl, seed); t = time.time()
    m, tr = G.run(X, y, "normal", seed=seed, mv=MOVES if mode == "bench" else G.MOVES); st = m.polish(max(m.cache.values(), key=lambda s: s.lp)); secs = time.time() - t
    tru = m.polish(truth(m, name)); rec = recovered(m, st, Xg, fg)
    return dict(mode=mode, target=name, lvl=lvl, seed=seed, recovered=rec, map=key(st), map_lp=round(st.lp, 2), map_lev=round(st.lev, 2), map_lpr=round(st.lpr, 2), truth=key(tru), truth_lp=round(tru.lp, 2),
                truth_lev=round(tru.lev, 2), truth_lpr=round(tru.lpr, 2), truth_minus_map=round(tru.lp - st.lp, 2), verdict="recovered" if rec else "search" if tru.lp > st.lp + 1e-6 else "score",
                truth_visited=any(s.top == tru.top and tuple(map(G.skel, s.trees)) == tuple(map(G.skel, tru.trees)) for t_ in tr for s in t_), n_scored=len(m.cache), acc=m.acc, secs=round(secs, 1))

if __name__ == "__main__":
    import multiprocessing as mp
    mode, names = sys.argv[1], sys.argv[2:] or list(TRUTH)
    jobs = [(mode, n, l, s) for s in range(3) for l in BC.LVL for n in names]
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 4))) as pool:
        for r in pool.imap(job, jobs): emit(r)
