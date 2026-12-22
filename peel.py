"""Every node is a linear regression.  mu = [rest Z beta] + ctx(F * g),  g = a + sum_j b_j phi_j(x).  Given the rest and the context, g is a sparse weighted regression of a working response t:
  multiply by f:  design F phi -> F f phi, t unchanged;    undo op:  t -> op^-1((t - Z beta) / F),  w -> w (dt/dg)^2 (delta method: the node's working response, linearised at the data).
phi_j, f from one list of simple functions. Proposals only: every state found is scored exactly (Model.fit + prior)."""
import numpy as np; from math import log; from model import *; from infer import frz, split
C1 = lambda e, c: ("sc", e, float(c))
def simple(X, vs):  # trees (free constants frozen at grid values), columns, bits
    p = X.shape[1]; x = [("x", j) for j in vs]; r = np.ptp(X, 0) + 1e-12; pr = [(a, b) for a in x for b in x if a != b]
    E = x + [(u, a) for u in U if u != "neg" for a in x] + [("mul", a, b) for a, b in pr if a < b] + [e for a, b in pr for e in (("div", a, b), ("mul", ("sq", b), a))] + [("add", a, b) for a, b in pr if a < b] + [("sub", a, b) for a, b in pr if a < b]
    if len(vs) <= 12: E += [(u, C1(a, k * np.pi / r[a[1]])) for a in x for u in ("sin", "cos") for k in np.arange(.5, 6.1, .5)] + [("exp", C1(a, s * k / r[a[1]])) for a in x for s in (1, -1) for k in (.5, 1, 2, 4, 8)]
    if len(vs) <= 6: E += [(u, g) for a, b in pr for u in ("ln", "exp", "sin", "cos", "sqrt", "sq") for g in (("div", a, b), *([("mul", a, b)] if a < b else []))]
    V = np.array([ev(e, X, None) for e in E]); ok = np.isfinite(V).all(1) & (np.ptp(V, 1) > 1e-9 * (1 + np.abs(V).max(1))) & (np.abs(V).max(1) < 1e9)
    E = [e for e, o in zip(E, ok) if o]; return E, V[ok], np.array([bits([split(e)[0]], p) for e in E])
UNDO = dict(inv=(lambda t: 1 / t, lambda t, g: t ** 4), sqrt=(lambda t: t * t, lambda t, g: 1 / (4 * t * t)), sq=(np.sqrt, lambda t, g: 4 * t), exp=(np.log, lambda t, g: t * t))
class Peel:
    def __init__(s, m, vs, rows=300):
        s.m, s.p = m, m.p; ix = np.linspace(0, m.N - 1, min(m.N, rows)).astype(int); s.X, s.y, s.N, s.n = m.X[ix], m.y[ix], m.N, len(ix); s.E, s.V, s.pr = simple(s.X, vs); s.V2 = s.V ** 2; s.L = log(m.N) / 2
        s.w = {"normal": np.ones(s.n), "lognormal": 1 / s.y ** 2, "poisson": 1 / np.maximum(s.y, 1)}[m.noise] if m.noise != "normal" else np.ones(s.n)
        I = [i for i, e in enumerate(s.E) if e[0] == "x" or e[0] in U and e[1][0] == "x"]; T = [(o, s.E[i], s.V[i] ** (1 if o == "mul" else -1), LN2 * (s.pr[i] + 4)) for i in I for o in ("mul", "div")]; s.f = [t for t in T if np.isfinite(t[2]).all()]; s.f = [t for t in s.f if not (t[0] == "div" and t[1][0] in ("inv", "exp"))]
        s.fv = np.array([t[2] for t in s.f]); s.fc = np.array([t[3] for t in s.f]); s.tab = {}
    def cost(s, R, w): return s.N / 2 * np.log(np.maximum(R, 1e-9 * (w * s.y * s.y).sum()) * s.n / max((w > 0).sum(), 1))
    def table(s, t, w, F, Q, w0):  # t ~ Z + F f (a + b phi): cost of the best phi for every further factor f
        sw = np.sqrt(w); r = t * sw; r = r - Q @ (Q.T @ r); H = s.fv * F * sw; k = Q.shape[1]; H1 = H - (H @ Q) @ Q.T; R = r @ r
        a = s.V @ (H * r).T; P = (s.V @ (H[:, :, None] * Q[None]).transpose(1, 0, 2).reshape(s.n, -1)).reshape(len(s.E), len(H), k) if k else np.zeros((len(s.E), len(H), 0)); q = s.V2 @ (H * H).T; d = q - (P ** 2).sum(2)
        x = s.V @ (H * H1).T; ff = (H1 * H1).sum(1); fr = H1 @ r; det = d * ff - x * x; g0 = np.where(d > 1e-7 * q, a * a / d, 0); g1 = np.where((det > 1e-7 * q * ff), (a * a * ff - 2 * a * x * fr + d * fr * fr) / det, 0)
        c = np.minimum(s.cost(R - g0, w0) + s.L, s.cost(R - g1, w0) + 2 * s.L + 6 * LN2) + LN2 * s.pr[:, None]; return np.nan_to_num(c, nan=INF).min(0) + s.fc
    def solve(s, t, w, F, Q, w0, kmax=4):  # best subset of {F, F phi_j} given the rest: adds, then swaps -> cost, [(index, b)], residual parts
        sw = np.sqrt(w); A = np.r_[F[None], s.V * F] * sw; r = t * sw; n0 = (A * A).sum(1); A = A - (A @ Q) @ Q.T; r = r - Q @ (Q.T @ r); n2, c, R = (A * A).sum(1), A @ r, r @ r; pen = LN2 * np.r_[6., s.pr] + s.L; ok = n2 > 1e-7 * n0; G = {}
        def add(S):  # cost of S + every i
            if not S: d, u, R0 = n2, c, R
            else:
                [G.setdefault(i, A @ A[i]) for i in S if i not in G]; C = np.array([G[i] for i in S]).T; W = C @ np.linalg.pinv(C[S]); d, u, R0 = n2 - (W * C).sum(1), c - W @ c[S], R - c[S] @ np.linalg.pinv(C[S]) @ c[S]
            v = np.where(ok & (d > 1e-7 * n2), s.cost(R0 - u * u / np.maximum(d, 1e-300), w0) + pen, INF); v[S] = INF; i = int(np.argmin(v)); return v[i] + pen[S].sum(), S + [i]
        best = (s.cost(R, w0), []); S = []
        while len(S) < kmax:
            v, S2 = add(S); i = 0
            while len(S2) > 1 and i < len(S2):
                v3, S3 = add(S2[:i] + S2[i + 1:]); i += 1
                if v3 < v - 1e-6: v, S2, i = v3, S3, 0
            if not v < best[0]: break
            S = S2; best = (v, S)
        S = best[1]; return best[0], list(zip(S, np.linalg.lstsq(A[S].T, r, rcond=None)[0])) if S else []
    def exact(s, top, R):  # exact score from the found constants
        T = sorted(map(split, R), key=lambda x: repr(x[0])); k = (top, tuple(t for t, _ in T))
        if k not in s.tab: l, v, _ = s.m.fit(top, k[1], np.array([c for _, th in T for c in th], float)); s.tab[k] = State(top, k[1], l if np.isfinite(l) else -INF, s.m.lprior(top, k[1]), v)
        return s.tab[k]
    def clean(s, st):  # greedy: drop a root, or replace a node by its child, while the exact score rises
        while True:
            R = [frz(e, iter(th)) for e, th in st.items()]; C = [(st.top, R[:k] + R[k + 1:]) for k in range(len(R))] + [(st.top, R[:k] + [sub(e, q, c)] + R[k + 1:]) for k, e in enumerate(R) for q in nodes(e) for c in kids(sub(e, q)) if sub(e, q) != ("1",)]
            b = max([s.exact(*c) for c in C], key=lambda s: s.lp, default=st)
            if b.lp <= st.lp + 1e-9: return st
            st = b
    def states(s, sol, ctx, rest):  # a solved regression -> candidate (top, frozen roots)
        g = [(s.E[i - 1], b) for i, b in sol if i]; a = sum(b for i, b in sol if not i); ops = [c[0] for c in ctx]; mult = all(o in ("mul", "div") for o in ops); one = [wrap(ctx, None)] if a and mult and ctx else []
        if not g: return [(0, one + rest)]
        out = [(0, [wrap(ctx, e) for e, _ in g] + one + rest)] if mult else []
        if len(g) + bool(a and ctx) > 1 or not mult: e, b = total(g, a * (ops[-1:] != ["exp"]) if ctx else 0); out += [(0, [wrap(ctx, e)] + rest)] + ([] if mult else [(0, [wrap(ctx, C1(e, b))] + rest)])
        if ops.count("exp") == 1 and ops[-1] == "exp" and all(o in ("mul", "div") for o in ops[:-1]) and not rest: out.append((1, [("ln", c[1]) for c in ctx[:-1]] + [e for e, _ in g]))
        return out
    def fwd(s, ctx, g):  # value of the context at g and its derivative
        v, d = g, np.ones(s.n)
        for o, *f in reversed(ctx):
            if f: h = ev(f[0], s.X, None) if f[0] not in s.fm else s.fm[f[0]]; h = 1 / h if o == "div" else h; s.fm.setdefault(f[0], ev(f[0], s.X, None)); v, d = v * h, d * h
            else: v, d = {"inv": lambda: (1 / v, -d / v ** 2), "sqrt": lambda: (np.sqrt(v), d / (2 * np.sqrt(v))), "sq": lambda: (v * v, 2 * v * d), "exp": lambda: (np.exp(v), d * np.exp(v))}[o]()
        return v, d
    def entry(s, ctx, t, w, base, Z, kmax=4, it=2):
        """Regression at the hole: first pilot = the data (t, w), then the fit itself, `it` times; cost in the units of y -> dict or None"""
        one, sw0 = np.ones(s.n), np.sqrt(s.w); on = len(Z) > 0; Q0 = np.linalg.qr((Z * sw0).T)[0] if on else np.zeros((s.n, 0)); best = None; lin = all(len(c) > 1 for c in ctx)
        if lin: F = s.fwd(ctx, one)[1]; T, W, Q = s.y, s.w, Q0
        else: F, T, W, Q = one, t, w, np.zeros((s.n, 0))
        for k in range(1 if lin else 1 + it):
            _, sol = s.solve(T, W, F, Q, W, kmax)
            if not sol: break
            g = np.array([one if i == 0 else s.V[i - 1] for i, _ in sol]).T @ [b for _, b in sol]; v, d = s.fwd(ctx, g)
            if not (np.isfinite(v).all() and np.isfinite(d).all()): break
            H = np.r_[Z, v[None]] * sw0; be = np.linalg.lstsq(H.T, s.y * sw0, rcond=None)[0]; r = s.y - be @ np.r_[Z, v[None]]; c = base + s.cost((s.w * r * r).sum(), s.w) + sum(s.L + LN2 * (6. if i == 0 else s.pr[i - 1]) for i, _ in sol)
            if best is None or c < best["c"]: best = dict(c=c, base=base, ctx=ctx, sol=sol, u=s.y - (be[:-1] @ Z if on else 0), T=T, W=W, F=F, Q=Q)
            if not lin: v, d = v * be[-1], d * be[-1]; T, W, F, Q = s.y - v + d * g, s.w, d, Q0
        return best
    def run(s, rest=(), icpt=True, depth=3, beam=8, wide=24):  # rest: frozen roots kept (their coefficients free)
        Z = np.array([np.ones(s.n)] * icpt + [ev(e, s.X, None) for e in rest]).reshape(-1, s.n); seen = set(); s.fm = {}
        front, out = [s.entry((), s.y, s.w, 0., Z)], []; front = [e for e in front if e]
        for d in range(depth + 1):
            out += front; cand = []
            if d == depth: break
            for e in sorted(front, key=lambda e: e["c"])[:beam]:
                ctx, base = e["ctx"], e["base"]; tb = s.table(e["T"], e["W"], e["F"], e["Q"], e["W"]) if len(ctx) < depth else []
                cand += [(v + base, ctx + (s.f[i][:2],), base + s.fc[i], None) for i, v in enumerate(tb)]
                if not (tw := s.hole(ctx, e["u"])): continue
                t, w = tw
                for op in UNDO:
                    if ctx and (ctx[-1][0], op) in (("inv", "inv"), ("sq", "sqrt"), ("sqrt", "sq")): continue
                    if (tw := s.undo(op, t, w)) and (n := s.entry(ctx + ((op,),), *tw, base + LN2 * (BITS[op] + LZ), Z)): cand.append((n["c"], n["ctx"], n["base"], n))
            front = []
            for c, ctx, base, e in sorted(cand, key=lambda e: e[0]):
                if ctx in seen: continue
                seen.add(ctx); e = e or s.entry(ctx, *(s.hole(ctx, s.y) or (s.y, s.w)), base, Z)
                if e: front.append(e)
                if len(front) == wide: break
        return [(e["c"], e["sol"], e["ctx"], list(rest)) for e in out]
    def hole(s, ctx, t):  # the data t carried down to the hole of ctx
        w = s.w
        for o, *f in ctx:
            if f: h = ev(f[0], s.X, None); h = 1 / h if o == "div" else h; t, w = t / h, w * h * h
            elif not (tw := s.undo(o, t, w)): return None
            else: t, w = tw
        return t, w
    def undo(s, op, t, w):  # data of the hole below op; points outside the range of op get weight 0
        if (w * t).sum() < 0: t = -t
        k = (t != 0) if op == "inv" else t > 0
        if k.mean() < .7: return None
        f, dg = UNDO[op]; u = np.where(k, t, 1); g = f(u); g, w = np.where(k, g, 0), np.where(k, w * dg(u, g), 0); return (g, w) if np.isfinite(g * g * w).all() else None
    def best(s, sols, nex=16, ncl=3):
        c = [q for _, sol, ctx, rest in sorted(sols, key=lambda q: q[0])[:nex] for q in s.states(sol, ctx, rest) if q[1]]; st = {(x.top, x.trees): x for x in [s.exact(*q) for q in c]}
        return max([s.clean(x) for x in sorted(st.values(), key=lambda x: -x.lp)[:ncl] if np.isfinite(x.lp)], key=lambda x: x.lp, default=s.exact(0, []))
def total(T, a):  # sum of b * tree as one tree scaled to its first coefficient -> tree, scale
    e, b1 = T[0]
    for f, b in T[1:]: r = b / b1; e = ("add", e, f) if abs(r - 1) < .1 else ("sub", e, f) if abs(r + 1) < .1 else ("add", e, C1(f, r))
    return (("sh", e, float(a / b1)) if a else e), b1
def wrap(ctx, e):  # put e (None: the constant 1) into the context, outermost operation first
    for c in reversed(ctx): e = (c[0], e) if len(c) == 1 else (c[0], e, c[1]) if e else c[1] if c[0] == "mul" else ("inv", c[1])
    return e
def pick(m, k=12):  # p > 12: the inputs of the best (factor, function) pairs
    P = Peel(m, range(m.p), 200); 
def peel(m):
    P = Peel(m, range(m.p)); X = [("x", j) for j in range(m.p)]; S = P.run(icpt=False) + P.run(rest=X); st = P.best(S)
    for _ in range(3):  # residual moves: each root in turn, given the others
        R = [frz(e, iter(th)) for e, th in st.items()] if st.top == 0 else []; new = max([st] + [P.best(P.run(rest=R[:k] + R[k + 1:], depth=2, beam=5)) for k in range(len(R) + 1) if 0 < len(R)], key=lambda x: x.lp)
        if new.lp <= st.lp + 1e-6: break
        st = new
    return st, P.tab, S
