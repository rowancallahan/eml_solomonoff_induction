"""Near-tie note: which terms of the reported equation could be exchanged for another at almost the same score.  Output only: nothing of the model, prior, scores or search changes.
note(m, st) -> [(term, its inputs, [(kind, tree, constants, nats, |r|)])], text(..) -> plain lines.  m = the fitted model of infer.fast, st = the reported state.
Candidates for a term: every scored equation that differs in this one term; the term with an input exchanged for one correlated above .8; another form of its input(s).  They are ranked by a fast score (one new column, the rest
of the equation linearised at its fit); the best SHOW + 1 per term get the exact score of model.py.  A candidate counts if it is finite on the data's box and its score is at most ln(20) below the reported one."""
import numpy as np; from collections import Counter; from model import *
ODDS, RMIN, SHOW, SLACK = 20, .8, 3, (.5, 2)  # SLACK: nats allowed for the error of the fast score, more if the new term has constants
inp = lambda e: sorted({sub(e, q)[1] for q in nodes(e) if sub(e, q)[0] == "x"})
put = lambda e, i, j: ("x", j) if e == ("x", i) else e if e[0] in ("x", "1") else (e[0], *[put(c, i, j) if isinstance(c, tuple) else c for c in e[1:]])
def forms(J):  # other forms of one input, or of a pair
    if len(J) == 2: a, b = (("x", j) for j in J); return [("mul", a, b), ("div", a, b), ("div", b, a)]
    return [x := ("x", J[0])] + [(u, x) for u in U if u != "neg"] + [(u, ("sc", x)) for u in ("sin", "cos", "exp")] if len(J) == 1 else []
def exact(m, st, k, e, th):  # model.score of st with root k replaced by e, also started from the constants found
    it = st.items(); it = sorted(it[:k] + [(e, th)] + it[k + 1:], key=lambda z: repr(z[0])); S = tuple(z[0] for z in it); x = m.score(st.top, S)
    lev, v, _ = m.fit(st.top, S, np.array([c for z in it for c in z[1]], float)); return State(st.top, S, lev, x.lpr, v) if lev > x.lev else x
def note(m, st):
    K, L, out = len(st.trees), np.log(ODDS), []; lev, v, J = m.fit(st.top, st.trees, st.v[1 + K:]); base = max(st.lp, lev + st.lpr); assert np.isfinite(lev) and base < st.lp + .5, (lev + st.lpr, st.lp)
    rr, R, cut = m.res(st.top, m.design(st.trees, v[1 + K:]) @ v[:1 + K]), np.abs(np.corrcoef(m.X.T)).reshape(m.p, m.p), np.cumsum([1 + K] + [nth(e) for e in st.trees]); found = {}
    for x in m.cache.values():  # scored equations with one other term
        if x.top == st.top and len(x.trees) == K and x.lp > base - L and len(d := list((Counter(x.trees) - Counter(st.trees)).elements())) == 1:
            o, = (Counter(st.trees) - Counter(x.trees)).elements(); found.setdefault(o, []).append(next((e, th) for e, th in x.items() if e == d[0]))
    for k, (e, th) in enumerate(st.items()):
        I, own = inp(e), [1 + k, *range(cut[k], cut[k + 1])]; Q = np.linalg.qr(np.delete(J, own, 1) / np.linalg.norm(np.delete(J, own, 1), axis=0))[0]; z = rr - J[:, 1 + k] * v[1 + k]; z = z - Q @ (Q.T @ z); old = ev(e, m.X, iter(th)); C, A = {}, []
        E = [(canon(f), None) for f in forms(I)] + [(canon(put(e, i, int(j))), th) for i in I for j in np.flatnonzero(R[i] > RMIN) if j not in I] + found.get(e, [])
        for f, t in E:
            if f in st.trees or skel(f) == skel(e): continue
            for c, q in ([(ev(f, m.X, iter(t)), t)] if t is not None else []) + (variants(f, m.X) if nth(f) or t is None else []):
                if not (np.isfinite(c).all() and np.ptp(c) > 0): continue
                r = abs(np.corrcoef(c, old)[0, 1]); w = J[:, 0] * c; w = w - Q @ (Q.T @ w)
                if not r < 1 - 1e-9 and set(inp(f)) <= set(I) or w @ w <= 1e-9 * (c @ c): continue  # the same function on these rows
                s = m.lev(max(z @ z - (z @ w) ** 2 / (w @ w), 0), len(v) - 1 - nth(e) + nth(f)) + m.lprior(st.top, tuple(sorted((*st.trees[:k], f, *st.trees[k + 1:]), key=repr)))
                if s > C.get(f, (-INF,))[0]: C[f] = s, q, r
        for f, (s, q, r) in sorted(C.items(), key=lambda a: -a[1][0])[:SHOW + 1]:
            if s < base - L - SLACK[0] - SLACK[1] * (nth(f) > 0): continue
            x = exact(m, st, k, f, q)
            if x.lp > base - L and m.finite([x]): A.append(("form" if set(inp(f)) == set(I) else "input", f, next(t for g, t in x.items() if g == f), base - x.lp, r))
        if A: out.append((show(e, iter(th)), I, sorted(A, key=lambda a: a[3])[:SHOW]))
    return out
def text(N):
    say = lambda k, f, t, d, r: show(f, iter(t)) + (f" (correlation {r:.3f})" if k == "input" else "") + (", equally likely" if abs(d) < .05 else f", odds {np.exp(d):.2g} to 1 against it" if d > 0 else f", which scores HIGHER, {np.exp(min(-d, np.log(1000))):.2g} to 1{' or more' if d < -np.log(1000) else ''}: the search missed it")
    return [(f"The form in {' and '.join(f'x{i + 1}' for i in I)} is not settled: instead of {e} also " if A[0][0] == "form" else f"{e} can be exchanged for ") + "; or ".join(say(*a) for a in A) + "." for e, I, A in N] + ["(Odds compare two equations only: the reported one and the one with this single term exchanged, refitted.)"] * bool(N)
