"""Deep-search moves for the single graph model v2 (graph_eml.py): extra MH kernels on the SAME posterior, plus the diagnosis harness.
usage: python deep_moves.py diag [names... | all] > results/deep_diag.jsonl    v2's own moves: truth vs sampler MAP under the v2 score (score or search problem?)
       python deep_moves.py bench [names... | all] > results/deep_bench.jsonl  the same with the deep moves switched on   (SWEEPS=n, NPROC=n; default: the 7 hard targets)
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
    "competitive inhib. 2 S/(0.5(1 + I/0.3) + S)": [(0, [(("div", x1, ("add", ("sc", x2), ("sh", x1))), (1 / .6, .5))]), (0, [(("inv", ("sh", ("div", ("sh", x2), x1))), (.6, .3))]),
                                                    (1, [(("ln", ("sh", ("div", ("sh", x2), x1))), (.6, .3))])],  # = (c + (c' + I) / S)^-1: the cheapest form
    "Haldane 2 S/(0.5 + S + S^2/3)": [(0, [(("div", x1, ("add", ("sc", ("sq", x1)), ("sh", x1))), (1 / 3, .5))]), (0, [(("div", x1, ("mul", ("sh", x1), ("sh", x1))), (.634, 2.366))])],
    "damped exp(-0.3 t) cos(2 t)": [(0, [(("mul", ("cos", ("sc", x1)), ("exp", ("sc", x1))), (2., -.3))])],
    "distance sqrt(x^2 + y^2)": [(0, [(("sqrt", ("add", ("sq", x1), ("sq", x2))), ())])],
}
# ---------------------------------------------------------------- deep moves: MH kernels on graph_eml's exact target (fast scores only shape the proposals)
NMAX, KMAX, DREP, UN, NODE, SUB = 14, 8, 3, list(G.U), 4.4, 100  # node cap per root, root cap, context depth one move may replace, unaries used by contexts, ~bits per node (proposal weights), data rows used by the fast scores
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
def grow(s, v, T0):
    """Contexts around a frozen subtree s with column v -> [(new subtree, column, new free constants, new nodes)]:  u(s), u(a(s)), u(a(u'(s))), a(s) with u, u' unary
    and a in {+1, -1, 1 - .} (compose with a unary / inverse / sqrt of a difference);  c + s, u(c + s), exp / sin / cos(c * s) with c on a 1-D grid (shift, rate, frequency);
    s op x_j, x_j op s, and s + c * t for a shallow t (rational-function denominators grow one term at a time)."""
    S = [(s, v, 0, 0)]; un = lambda C, us=UN: [((u, t), G.U[u](w), c, n + 1) for t, w, c, n in C for u in us]; A1 = un(S); r, md, lo = np.ptp(v) + 1e-12, np.median(np.abs(v)) + 1e-12, v.min()
    fx = [(e, w2, 0, n + a) for t, w, _, n in S + A1 for e, w2, a in ((("sh", t, Fr(1)), w + 1, 1), (("sh", t, Fr(-1)), w - 1, 1), (("sub", ONE, t), 1 - w, 2))]
    sh = [(("sh", s, float(c)), v + c, 1, 1) for c in [k * md for k in (.01, .03, .1, .3, 1, 3, 10)] + [-k * lo for k in (.3, .6, .9, .97) if lo > 0]]
    sc = lambda cs: [(("sc", s, float(c)), c * v, 1, 1) for c in cs]; rate = [g * k / r for g in (1, -1) for k in (.25, .5, 1, 2, 4, 8)]; freq = np.arange(.5, 8.01, .5) * np.pi / r
    bi = [(e, G.B[o](*((v, w) if e[1] is s else (w, v))), 0, 1 + n) for t, w, n in T0 if t[0] == "x" and t != s for o in G.B for e in [(o, s, t)] + [(o, t, s)] * (o not in G.COMM)]
    lin = [(("add", s, ("sc", t, float(c))), v + c * w, 1, 2 + n) for t, w, n in T0 if t != s for c in md / (np.median(np.abs(w)) + 1e-12) * np.array([-3, -1, -.3, -.1, .1, .3, 1, 3.])]
    C = A1 + fx[:3] + un(A1 + fx[3:]) + sh + un(sh, [u for u in UN if u not in ("exp", "neg")]) + un(sc(rate), [u for u in UN if u == "exp"]) + un(sc(freq), [u for u in UN if u in ("sin", "cos")]) + bi + lin
    return C, np.array([c[1] for c in C], float).reshape(len(C), len(v)), np.array([c[2] for c in C], int), np.array([c[3] for c in C], int)
def prep(m, t, F):  # projection onto [1, rows of F] in the working space of top t, on the <= SUB data rows used by the fast scores
    ix, sw, wm, tc, zz = m.fs[t]; Fc = (F - (F @ wm)[..., None]) * sw; Q = np.linalg.qr(Fc.T)[0] if len(F) else np.zeros((len(ix), 0)); r = tc - Q @ (Q.T @ tc); return Q, r, zz - r @ r
def fast(m, t, pr, C, d):
    """Fast log evidence (working response of top t) of the mean a + b . F + b' * (one row of C), per row of C;  C = None: of a + b . F alone.  pr = prep(m, t, F)."""
    ix, sw, wm, tc, zz = m.fs[t]; Q, r, R0 = pr; sc = m.W[t].zz / zz
    if C is None: return m.pre(t, sc * R0, d)
    Cc = (C - (C @ wm)[..., None]) * sw; Cp = Cc - (Cc @ Q) @ Q.T; n2 = (Cp ** 2).sum(1)
    return np.nan_to_num(m.pre(t, sc * (R0 + np.where(n2 > 1e-8 * (Cc ** 2).sum(1), (Cp @ r) ** 2 / n2, np.nan)), d), nan=-G.INF)
OPI = {o: i for i, o in enumerate([*G.BITS, "x", "1"])}
@functools.lru_cache(maxsize=256)
def table(m, st):
    """Every neighbour of st under the deep move, as labels (root k or -1, path, new subtree or None) with fast scores `gain` and a size penalty `pen`:
    swap: root k with the top <= DREP levels of any subtree replaced by a context (grow) around one of its sub-subtrees, or by that sub-subtree (wrap / unwrap / swap);
    add:  a new root = a leaf, a context around a leaf, or a clone of a root with free constants at another grid value (sum of exponentials);   delete: any root."""
    if "fs" not in m.__dict__:  # the data rows used by the fast scores; memo of grow()
        ix = np.linspace(0, m.N - 1, min(m.N, SUB)).astype(int); m.Xs, m.fs, m.gm = m.X[ix], {}, {}
        for t_, W in m.W.items(): sw = W.sw[ix]; wm = sw ** 2 / (sw ** 2).sum(); r = W.tc[ix] / sw; tc = (r - r @ wm) * sw; m.fs[t_] = (ix, sw, wm, tc, tc @ tc)
    t, K, X = st.top, len(st.trees), m.Xs; it = st.items(); fz = [frz(e, iter(th)) for e, th in it]; nt = [len(th) for _, th in it]; n0 = sum(nt); F = np.array([G.ev(e, X, None) for e in fz]).reshape(K, len(X))
    T0 = [(("x", j), X[:, j], 1) for j in range(m.p)]; T0 += [((u, a), G.U[u](w), 2) for u in UN for a, w, _ in T0]; pr = {k: prep(m, t, np.delete(F, k, 0)) for k in range(K)} | {-1: prep(m, t, F)}
    blocks, lev, nn, ks, pen, nc, op = [], [], [], [], [], [], []
    def add(k, q, G_, c0, n_old, n_new, extra=()):  # G_ = grow(...): contexts placed at path q of root k (k = -1: a new root); c0: constants of the rest of the root; extra: one more (subtree, column)
        C, V, cn, nd = G_
        if extra: C, V, cn, nd = C + [extra], np.r_[V, extra[1][None]], np.r_[cn, 0], np.r_[nd, 0]
        V = up(fz[k], q, V, X) if k >= 0 else V; ok = np.isfinite(V).all(1) & (np.abs(V).max(1, initial=0) < 1e12); ix = np.flatnonzero(ok); n = n_new + nd[ix]; c = c0 + cn[ix]
        blocks.append((k, q, C, ix)); nn.append(n); ks.append(np.full(len(ix), k)); nc.append(c); op.append([OPI[C[i][0][0]] for i in ix] if not q else np.full(len(ix), OPI[fz[k][0]])); pen.append(G.LN2 * NODE * (n - n_old))
        lev.append(np.where((n <= NMAX) & (k >= 0 or K < KMAX), fast(m, t, pr[k], V[ix], K + (k < 0) + n0 - (nt[k] if k >= 0 else 0) + c), -G.INF))
    def gr(s):
        if s not in m.gm:
            if len(m.gm) > 300: m.gm.clear()
            m.gm[s] = grow(s, G.ev(s, X, None), T0)
        return m.gm[s]
    for k, e in enumerate(fz):
        for q in G.nodes(e):
            s = G.sub(e, q)
            for r in [r for r in G.nodes(s) if len(r) <= DREP]:
                s2 = G.sub(s, r); add(k, q, gr(s2), nt[k] - nfl(s) + nfl(s2), len(G.nodes(e)), len(G.nodes(e)) - len(G.nodes(s)) + len(G.nodes(s2)), (s2, G.ev(s2, X, None)) if r else ())
        if nt[k] and (V := G.variants(st.trees[k], X)):
            add(-1, (), ([(frz(st.trees[k], iter(th)),) for _, th in V], np.array([v for v, _ in V]), np.full(len(V), nt[k]), np.full(len(V), len(G.nodes(e)) - 1)), 0, 0, 1)
        blocks.append((k, (), [(None,)], [0])); nn.append([0]); ks.append([k]); nc.append([0]); op.append([-1]); lev.append([fast(m, t, pr[k], None, K - 1 + n0 - nt[k])]); pen.append([-G.LN2 * NODE * len(G.nodes(e))])
    for a, w, _ in T0[:m.p]: add(-1, (), gr(a), 0, 0, 1, (a, w))
    cat = np.concatenate; return NS(gain=cat(lev) - fast(m, t, pr[-1], None, K + n0), pen=cat(pen), blocks=blocks, off=np.cumsum([0] + [len(b[3]) for b in blocks]), nn=cat(nn), k=cat(ks), nc=cat(nc), op=cat(op), it=it, fz=fz)
def lw(T, beta, pen=1):  # pen = 1: locally balanced, sqrt of the (fast, tempered) posterior ratio;  pen = 0: greedy on the fit (swaps do not pay for size, adds / deletes do)
    return (beta * T.gain - T.pen) / 2 if pen else beta * T.gain - np.where((T.k < 0) | (T.nn == 0), T.pen, 0) / 2
def build(T, i):  # items of the state that label i of table T proposes
    b = int(np.searchsorted(T.off, i, "right")) - 1; k, q, C, ix = T.blocks[b]; c = C[ix[i - T.off[b]]][0]
    return [x for j, x in enumerate(T.it) if j != k] + ([split(G.sub(T.fz[k], q, c) if k >= 0 else c)] if c else [])
def qto(st, T, tgt, beta, pen=1):  # log prob that the deep proposal at st gives tgt: sum over every label that builds it (found by root, size, constants, top node; then built)
    a, b = Counter(st.trees), Counter(tgt.trees); rem, new = list((a - b).elements()), list((b - a).elements()); w = lw(T, beta, pen)
    if len(rem) > 1 or len(new) > 1 or not rem + new or st.top != tgt.top: return -G.INF
    ok = np.isin(T.k, [k for k, e in enumerate(st.trees) if e in rem] or [-1]) & np.isfinite(w) & ((T.nn == len(G.nodes(new[0]))) & (T.nc == G.nth(new[0])) & (T.op == OPI[new[0][0]]) if new else T.nn == 0)
    idx = [i for i in np.flatnonzero(ok) if sorted(e for e, _ in build(T, i)) == sorted(tgt.trees)]; return logsumexp(w[idx]) - logsumexp(w) if idx else -G.INF
def pair(m, st, side):  # the partner of st if st is the `side` (1: log form, 0: product form) of a valid factor pair, else None
    y = partner(m, st) if st.top == side else None; return y if y is not None and y.lev > -G.INF and partner(m, y) is st else None
def walk(m, ch, n):
    """n labels, one accept / reject. n = 1: informed wrap / unwrap / swap of a context, add / delete / clone of a root. n = 2: first label greedy on the fit (a context
    that fits better but costs more bits), second by the usual weights (e.g. delete the root the new context made redundant). A product-form state may first be opened
    into its log form (prob 1/2), a log-form result may be closed into its product form (prob 1/2). The reverse proposal is the same path backwards: MH on path probabilities."""
    x, b, h = ch.st, ch.beta, lambda p: np.log(.5) * (p is not None); pu = pair(m, x, 0); P = [pu if pu is not None and ch.rng.random() < .5 else x]; lq = h(pu)
    for j in range(n):
        T = table(m, P[-1]); z = m.state(x.top if P[0] is x else 1, build(T, G.sample(ch.rng, lw(T, b, j == n - 1))))
        if z.lev == -G.INF or z in P: return
        lq += qto(P[-1], T, z, b, j == n - 1); P.append(z)
    py = pair(m, P[-1], 1); y = py if py is not None and ch.rng.random() < .5 else P[-1]
    if y is x: return
    lu = np.log(ch.rng.random()); a = b * (y.lev - x.lev) + y.lpr - x.lpr - lq - h(py) + h(pair(m, y, 0)) + h(pair(m, P[0], 1))  # the reverse tables are built only if needed
    if lu < a and lu < a + sum(qto(P[n - i], table(m, P[n - i]), P[n - i - 1], b, i == n - 1) for i in range(n)): ch.st = y; ch.acc[ch.mv] = ch.acc.get(ch.mv, 0) + 1
def deep(m, ch): walk(m, ch, 1)
def deep2(m, ch): walk(m, ch, 2)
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
G.Model.deep, G.Model.deep2, G.Model.factor = deep, deep2, factor; MOVES = {**G.MOVES, **dict(zip(("deep", "deep2", "factor"), map(float, os.environ.get("DEEPW", ".04,.08,.04").split(","))))}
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

def dbcheck(steps=400000, data=0):
    """Detailed balance of the deep moves against exact enumeration on a tiny graph space (p = 1, N = 40, unaries {exp, ln}, <= 3 nodes per root, <= 2 roots):
    (1) the space is closed under the moves; (2) the summed label probabilities qto() equal the proposal's actual distribution over states, rows sum to 1;
    (3) pi(x) P(x, y) = pi(y) P(y, x) for the exact transition matrix, pi P = pi; (4) a long run of the real kernels (+ a flip of the top): its transition frequencies out of every state visited >= 1000 times match the exact matrix
    (within 4 standard errors), and its visit frequencies match pi (loosely: states behind rarely accepted moves mix slowly)."""
    global UN, NMAX, KMAX, table
    UN, NMAX, KMAX, table = ["exp", "ln"], 3, 2, functools.lru_cache(None)(getattr(table, "__wrapped__", table)); rng = np.random.default_rng(0); X = rng.uniform(.5, 3, (40, 1))
    y = np.exp(.3 * X[:, 0]) + .8 * np.exp(-X[:, 0]) + .35 * rng.standard_normal(40) if data == 0 else 1.5 * X[:, 0] * np.exp(.25 * rng.standard_normal(40))  # data 1: a power law, so factor pairs carry mass
    m = G.Model(X, y); m.build(level=0); S, Q, Q0, todo = {}, {}, {}, [m.state(0, [])]
    while todo:  # closure; Q[x][y] = proposal probability of the deep move, accumulated label by label
        x = todo.pop()
        if x in S: continue
        S[x] = len(S); T = table(m, x); Q[x], Q0[x] = {}, {}
        for q, pen in ((Q[x], 1), (Q0[x], 0)):
            w = lw(T, 1., pen); w = np.exp(w - logsumexp(w))
            for i in np.flatnonzero(w > 0): y = m.state(x.top, build(T, i)); q[y] = q.get(y, 0) + w[i]
            assert abs(sum(q.values()) - 1) < 1e-9
        p = partner(m, x); todo += [y for y in list(Q[x]) + [p] * (p is not None) + [m.state(1 - x.top, x.items())] if y.lev > -G.INF]
    n = len(S); pi = np.array([x.lp for x in S]); pi = np.exp(pi - logsumexp(pi)); P = np.zeros((n, n)); pd, p2, pf, nq = .4, .3, .2, 0  # move mix of the test chain: deep, deep2, factor, and a plain flip of the exp top (so that the chain is irreducible)
    opt = lambda a, side: [(a, 1.)] if pair(m, a, side) is None else [(a, .5), (pair(m, a, side), .5)]; half = lambda a, side: 1. if pair(m, a, side) is None else .5
    for x, i in S.items():
        for y, qxy in Q[x].items():  # qto() = the proposal's actual distribution over states, for both weightings
            if y in S and y is not x: nq += 1; assert abs(np.exp(qto(x, table(m, x), y, 1.)) - qxy) < 1e-9 * qxy and abs(np.exp(qto(x, table(m, x), y, 1., 0)) - Q0[x][y]) < 1e-9 * Q0[x][y], (key(x), key(y))
        for u, ps in opt(x, 0):  # every path x (-> u) -> y (-> y2) of deep, x (-> u) -> z -> y (-> y2) of deep2
            for (y, q1), (y2, pe) in [(t, o) for t in Q[u].items() if t[0] in S and t[0] is not u for o in opt(t[0], 1)]:
                if y2 is not x: f = ps * q1 * pe; P[i, S[y2]] += pd * f * min(1, pi[S[y2]] * half(y2, 0) * Q[y].get(u, 0) * half(u, 1) / (pi[i] * f))
            for (z, q0), (y, q1), (y2, pe) in [(tz, ty, o) for tz in Q0[u].items() if tz[0] in S and tz[0] is not u for ty in Q[tz[0]].items() if ty[0] in S and ty[0] not in (u, tz[0]) for o in opt(ty[0], 1)]:
                if y2 is not x: f = ps * q0 * q1 * pe; P[i, S[y2]] += p2 * f * min(1, pi[S[y2]] * half(y2, 0) * Q0[y].get(z, 0) * Q[z].get(u, 0) * half(u, 1) / (pi[i] * f))
        p = partner(m, x)
        if p is not None and p.lev > -G.INF and partner(m, p) is x: P[i, S[p]] += pf * min(1, pi[S[p]] / pi[i])
        if (f := m.state(1 - x.top, x.items())) in S: P[i, S[f]] += (1 - pd - p2 - pf) * min(1, pi[S[f]] / pi[i])
    P[np.diag_indices(n)] = 1 - P.sum(1); flow = pi[:, None] * P; db = np.abs(flow - flow.T).max(); st = np.abs(pi @ P - pi).max(); assert db < 1e-12 and st < 1e-12 and P.min() >= 0, (db, st)
    ch = G.Chain(m.state(0, []), 1., 0); cnt, C = np.zeros(n), np.zeros((n, n))
    for _ in range(steps):
        ch.mv = ("deep", "deep2", "factor", "flip")[ch.rng.choice(4, p=(pd, p2, pf, 1 - pd - p2 - pf))]; i = S[ch.st]; cnt[i] += 1
        if ch.mv == "flip": ch.mh(m.state(1 - ch.st.top, ch.st.items()), 0.)
        else: getattr(m, ch.mv)(ch)
        C[i, S[ch.st]] += 1
    big = cnt >= 1000; E = cnt[big, None] * P[big]; com = E >= 5  # empirical transition counts vs the exact matrix, in standard errors: cell by cell where >= 5 are expected, the rare cells of a row pooled
    dev = np.where(com, np.abs(C[big] - E) / np.sqrt(E * (1 - P[big]) + 1e-12), 0); rare = np.abs((C[big] * ~com).sum(1) - (E * ~com).sum(1)) / np.sqrt((E * ~com).sum(1) + 1)
    ks = list(S); bi = np.flatnonzero(big); r, c = np.unravel_index(np.argmax(dev), dev.shape); worst = (key(ks[bi[r]]), key(ks[c]), int(C[bi[r], c]), int(cnt[bi[r]]), float(P[bi[r], c]))
    top = np.argsort(-pi)[:8]; vis = cnt > 0; err = np.abs(cnt / steps - pi / pi[vis].sum())[vis].max(); ks = list(S)  # states behind a rarely accepted factor pair may stay unvisited: compare on the visited set
    emit(dict(suite="dbcheck", data=data, states=n, state_pairs=nq, clone_states=sum(len(set(x.trees)) < len(x.trees) for x in S), factor_pairs=int(sum(partner(m, x) in S and partner(m, partner(m, x)) is x for x in S if partner(m, x) is not None)) // 2,
              max_db_violation=db, max_stationarity_violation=st, steps=steps, acc=ch.acc, rows_checked=int(big.sum()), cells_checked=int(com.sum()), max_transition_dev_se=dev.max(), max_pooled_rare_dev_se=rare.max(), worst_transition=worst, max_abs_visit_minus_mass=err, unvisited_mass=1 - pi[vis].sum(), top=[(key(ks[i]), round(pi[i], 4), round(cnt[i] / steps, 4)) for i in top]))
    assert dev.max() < 4 and rare.max() < 4 and err < .05 and pi[vis].sum() > .95, (dev.max(), rare.max(), err)

def job(a):
    mode, name, lvl, seed = a; X, y, Xg, fg = BC.data(name, lvl, seed); t = time.time()
    m = G.Model(X, y); tr = G.run(m, seed=seed, mv=MOVES if mode == "bench" else G.MOVES, sweeps=int(os.environ.get("SWEEPS", 300 if mode == "bench" else 40))); b = max(m.finite(), key=lambda s: s.lp); st = m.polish(b); st = st if m.finite([st]) else b; secs = time.time() - t
    rec = recovered(m, st, Xg, fg); base = dict(mode=mode, target=name, lvl=lvl, seed=seed, recovered=rec, map=key(st), map_lp=round(st.lp, 2), n_scored=len(m.cache), acc=m.acc, secs=round(secs, 1))
    if name not in TRUTH: return base
    tru = m.polish(truth(m, name)); sc = {}
    for n in (1000, 3000, 10000):  # the same two structures refit on more data (same noise): does the truth overtake the N = 300 MAP?
        Xn, yn, _, _ = BC.data(name, lvl, seed, n=n); M = G.Model(Xn, yn); lp = [M.fit(s.top, s.trees, s.v[1 + len(s.trees):])[0] + M.lprior(s.top, s.trees) for s in (tru, st)]; sc[n] = round(lp[0] - lp[1], 2)
    return dict(base, truth_minus_map_at_N=sc, map_lev=round(st.lev, 2), map_lpr=round(st.lpr, 2), truth=key(tru), truth_lp=round(tru.lp, 2),
                truth_lev=round(tru.lev, 2), truth_lpr=round(tru.lpr, 2), truth_minus_map=round(tru.lp - st.lp, 2), verdict="recovered" if rec else "search" if tru.lp > st.lp + 1e-6 else "score",
                truth_visited=any(s.top == tru.top and tuple(map(G.skel, s.trees)) == tuple(map(G.skel, tru.trees)) for t_ in tr for s in t_))

if __name__ == "__main__":
    import multiprocessing as mp
    mode, names = sys.argv[1], sys.argv[2:] or list(TRUTH)
    if names == ["all"]: names = list(BC.T)
    if mode == "dbcheck": dbcheck(data=0); dbcheck(data=1); sys.exit()
    jobs = [(mode, n, l, s) for s in range(3) for l in BC.LVL for n in names]
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 4))) as pool:
        for r in pool.imap(job, jobs): emit(r)
