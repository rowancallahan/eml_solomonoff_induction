"""Near-tie note: which terms of the reported equation could be exchanged for another at almost the same score.  Output only: nothing of the model, prior, scores or search changes.
note(m, st) -> [(term, its inputs, [(kind, tree, constants, nats, |r|)])], text(..) -> plain lines.  m = the fitted model of infer.fast, st = the reported state.  stop: end by the clock; terms not finished by then are named in left.
Candidates for a term: every scored equation that differs in this one term; the term with an input exchanged for one correlated above .8; another form of its input(s).  They are ranked by a fast score (one new column, the rest
of the equation linearised at its fit); the best SHOW + 1 per term get the exact score of model.py.  A candidate counts if it is finite on the data's box and its score is at most ln(ODDS) below the reported one."""
import time, numpy as np; from collections import Counter; from model import *
ODDS, RMIN, SHOW, SLACK = 3, .8, 3, (.5, 2)  # SLACK: nats allowed for the error of the fast score, more if the new term has constants
inp = lambda e: sorted({sub(e, q)[1] for q in nodes(e) if sub(e, q)[0] == "x"})
put = lambda e, i, j: ("x", j) if e == ("x", i) else e if e[0] in ("x", "1") else (e[0], *[put(c, i, j) if isinstance(c, tuple) else c for c in e[1:]])
def forms(J):  # other forms of one input, or of a pair
    if len(J) == 2: a, b = (("x", j) for j in J); return [("mul", a, b), ("div", a, b), ("div", b, a)]
    return [x := ("x", J[0])] + [(u, x) for u in U if u != "neg"] + [(u, ("sc", x)) for u in ("sin", "cos", "exp")] if len(J) == 1 else []
def exact(m, st, k, e, th, fit, late):  # model.score of st with root k replaced by e, also started from the constants found; None: not finished in time
    it = st.items(); it = sorted(it[:k] + [(e, th)] + it[k + 1:], key=lambda z: repr(z[0])); S, lev, v = tuple(z[0] for z in it), -INF, None
    for d in [*range(NST if any(map(nth, S)) else 1), None]:
        th0 = [z[1] for z in it] if d is None else [m.init(t, d + 4 * S[:i].count(t)) for i, t in enumerate(S)]
        if late(): return None
        if None not in th0 and ((l := fit(st.top, S, np.array([c for t in th0 for c in t], float)))[0] > lev or v is None): lev, v, _ = l
    return State(st.top, S, lev, m.lprior(st.top, S), v)
def slope(m, trees, v):  # Jacobian of the residuals at v = (a, b, constants), normal noise, additive output: as in Model.fit, but without a refit
    K = len(trees); th = v[1 + K:]; D = m.design(trees, th); J = np.c_[-D, np.empty((m.N, len(th)))]; own = [k for k, e in enumerate(trees) for _ in range(nth(e))]
    for i, k in enumerate(own): h = 1e-7 * (1 + abs(th[i])); J[:, 1 + K + i] = -v[1 + k] * (m.design(trees, th + h * (np.arange(len(th)) == i))[:, 1 + k] - D[:, 1 + k]) / h
    return J
def note(m, st, stop=INF, left=None, st0=None):  # st0: the state before the intercept test (its constants gave the score); st itself if none
    assert m.H is None, "not for equations with a background"; K, L, out, cost = len(st.trees), np.log(ODDS), [], 0.; late = lambda: time.time() + cost > stop  # cost: the slowest refit so far, so that no new one runs far past the end
    def fit(*a): nonlocal cost; t = time.time(); r = m.fit(*a); cost = max(cost, time.time() - t); return r
    v, base, t = (st0 or st).v, st.lp, time.time(); J = slope(m, st.trees, v); cost = 10 * (time.time() - t)  # no refit of the reported equation: it may end elsewhere, without a score; a refit takes about 10 slopes
    assert st.top == 0 and np.isfinite(base) and np.isfinite(J).all() and (np.abs(J).max(0) > 0).all(), "the reported equation has no finite score"
    rr, cut = m.res(st.top, m.design(st.trees, v[1 + K:]) @ v[:1 + K]), np.cumsum([1 + K] + [nth(e) for e in st.trees]); found = {}
    sd = m.X.std(0); Z = np.divide(m.X - m.X.mean(0), sd, where=sd > 0, out=np.zeros_like(m.X)); R = lambda i: np.abs(Z.T @ Z[:, i]) / m.N  # |correlation| of input i with every input; 0 for a constant one
    for x in m.cache.values():  # scored equations with one other term
        if x.top == st.top and len(x.trees) == K and x.lp > base - L and len(d := list((Counter(x.trees) - Counter(st.trees)).elements())) == 1:
            o, = (Counter(st.trees) - Counter(x.trees)).elements(); found.setdefault(o, []).append(next((e, th) for e, th in x.items() if e == d[0]))
    for k, (e, th) in enumerate(st.items()):
        I, own = inp(e), [1 + k, *range(cut[k], cut[k + 1])]; Q = np.linalg.qr(np.delete(J, own, 1) / np.linalg.norm(np.delete(J, own, 1), axis=0))[0]; z = rr - J[:, 1 + k] * v[1 + k]; z = z - Q @ (Q.T @ z); old = ev(e, m.X, iter(th)); C, A = {}, []
        E = [(canon(f), None) for f in forms(I)] + [(canon(put(e, i, int(j))), th) for i in I for j in np.flatnonzero(R(i) > RMIN) if j not in I] + found.get(e, [])
        for f, t in E:
            if late(): break
            if f in st.trees or skel(f) == skel(e): continue
            for c, q in ([(ev(f, m.X, iter(t)), t)] if t is not None else []) + (variants(f, m.X) if nth(f) or t is None else []):
                if not (np.isfinite(c).all() and np.ptp(c) > 0): continue
                r = abs(np.corrcoef(c, old)[0, 1]); w = J[:, 0] * c; w = w - Q @ (Q.T @ w)
                if not r < 1 - 1e-9 and set(inp(f)) <= set(I) or w @ w <= 1e-9 * (c @ c): continue  # the same function on these rows
                s = m.lev(max(z @ z - (z @ w) ** 2 / (w @ w), 0), len(v) - 1 - nth(e) + nth(f)) + m.lprior(st.top, tuple(sorted((*st.trees[:k], f, *st.trees[k + 1:]), key=repr)))
                if s > C.get(f, (-INF,))[0]: C[f] = s, q, r
        for f, (s, q, r) in sorted(C.items(), key=lambda a: -a[1][0])[:SHOW + 1]:
            if s < base - L - SLACK[0] - SLACK[1] * (nth(f) > 0): continue
            x = exact(m, st, k, f, q, fit, late)
            if x and x.lp > base - L and m.finite([x]): A.append(("form" if set(inp(f)) == set(I) else "input", f, next(t for g, t in x.items() if g == f), base - x.lp, r))
        if late(): left is None or left.append(show(e, iter(th)))
        elif A: out.append((show(e, iter(th)), I, sorted(A, key=lambda a: a[3])[:SHOW]))
    return out
def text(N):  # one line per term, neutral: which of the two is true is not said
    say = lambda k, f, t, d, r: show(f, iter(t)) + (f" (correlation {r:.3f})" if k == "input" else "") + (", equally likely" if abs(d) < .05 else f", {np.exp(min(abs(d), 7)):.2g} to 1 for the {'first' if d > 0 else 'second'}")
    return [f"Not settled between {e} and " + "; or ".join(say(*a) for a in A) + "." for e, I, A in N] + ["(Odds compare two equations only: the reported one and the one with this single term exchanged, refitted.)"] * bool(N)
