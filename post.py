"""Statements about the posterior, made from the scored equations; the search, the scores and the reported equation are not touched (notes/theory.md, "What the output says").
given(m, st): posterior of the numbers v = (intercept, coefficients, free constants) of one equation: Student t with centre, covariance scale and degrees of freedom.  EXACT for normal noise with linear output (or ln y with exp output) and no free constant:
  b | y ~ t_nu(q b^, q S / nu (Z'Z)^-1),  q = g / (1 + g), g = N,  S = rss + (tss - rss) / (1 + g),  nu = N - 1 with an intercept (Z centred, tss around the mean), N without;  intercept: the same integral, flat prior.
  g with a prior (hyper-g/n): the mixture of these over g, weights = p(g | y, equation).  Otherwise LAPLACE: the same formula for the model linearised at the fit; Poisson: normal, inverse information.
averaged(..): given that a term is in the equation, the mixture of these over the scored equations that hold it.  groups, terms, inputs: shares AMONG THE EQUATIONS FOUND; equations never scored are not counted."""
import numpy as np, model as M; from scipy.special import stdtr, stdtrit, ndtr, ndtri, logsumexp; from scipy.optimize import brentq
LEVELS = (.8, .95)
def jac(m, st):  # (with a background: not covered)
    assert m.H is None
    return jac_(m, st)
def jac_(m, st):  # d (fitted value in the space of the residuals) / d v
    K, v = len(st.trees), st.v; D = m.design(st.trees, v[1 + K:]); c, th = v[:1 + K], v[1 + K:]; eta = D @ c; h = 1e-6 * (1 + np.abs(eta)); g = -(m.res(st.top, eta + h) - m.res(st.top, eta - h)) / (2 * h); J = [g[:, None] * D]
    for i in range(len(th)):
        d = np.zeros(len(th)); d[i] = 1e-5 * (1 + abs(th[i])); v_ = (m.design(st.trees, th + d) - m.design(st.trees, th - d)) @ c / (2 * d[i])
        if not np.isfinite(v_).all(): d[i] = 1e-7 * (1 + abs(th[i])); v_ = (m.design(st.trees, th + d) - D) @ c / d[i]  # a constant on the edge of its range, sqrt(c + x) with c = 0 = min x: the one-sided step of Model.fit
        J.append((g * v_)[:, None])
    return np.hstack(J), m.res(st.top, eta)
def given(m, st, prior="N"):  # -> [(weight, centre, sd, nu)], intercept in?, exact?     prior on the coefficients: "N": g = N; "hyper": hyper-g/n, a mixture over g; "flat": g -> infinity, the classical interval
    K, icept = len(st.trees), bool(st.v[0] != 0 or st.top or not len(st.trees)); J, r = jac(m, st); J = J[:, not icept:]; n = np.linalg.norm(J, axis=0); C = np.diag(np.linalg.inv((J / n).T @ (J / n))) / n ** 2; at = np.array(st.v, float); full = lambda V: np.sqrt(V if icept else np.r_[0., V]); linear = (m.noise, st.top) in (("normal", 0), ("lognormal", 1)); exact = linear and not any(map(M.nth, st.trees))
    if m.noise == "poisson": return [(1., at, full(C), np.inf)], icept, False
    nu = m.N - icept; rss = r @ r; tss = m.zz if icept else m.z @ m.z; d = J.shape[1] - icept; z = m.design(st.trees, st.v[1 + K:])[:, 1:].mean(0) if icept and linear else np.zeros(K)
    if prior == "flat" or not d: return [(1., at, full(rss / (nu - d) * C), nu - d)], icept, exact
    out = []
    for g, w in zip(*(M.hyper(m.N, nu, d, max(rss / tss, 1e-15))[:2] if prior == "hyper" else ([m.N], [1.]))):
        if w < 1e-9: continue
        q = g / (1 + g); V = q * C; c = at.copy()
        if icept: V[0] += (1 - q) / n[0] ** 2
        if linear: c[1:1 + K] *= q; c[0] += (1 - q) * (z @ at[1:1 + K])
        out.append((w, c, full((rss + (tss - rss) / (1 + g)) / nu * V), nu))
    return out, icept, exact
def ends(P):  # P: weights, centres, sds, degrees of freedom of a mixture of t's -> {level: (low, high)}
    a, c, sd, nu = (np.array(x, float) for x in P); a = a / a.sum(); T = lambda p: stdtrit(nu, p) if np.isfinite(nu).all() else ndtri(p) * np.ones(len(a)); F = lambda x: a @ (stdtr(nu, (x - c) / sd) if np.isfinite(nu).all() else ndtr((x - c) / sd))
    def at(p): x = c + sd * T(p); return float(x[0]) if len(x) == 1 or np.ptp(x) == 0 else brentq(lambda v: F(v) - p, x.min() - 1e-9 * sd.max(), x.max() + 1e-9 * sd.max(), xtol=1e-12 * (1 + np.abs(x).max()))  # the quantile of a mixture lies between those of its parts
    return {l: (at((1 - l) / 2), at((1 + l) / 2)) for l in LEVELS}
def part(G, j): return [g[0] for g in G], [g[1][j] for g in G], [g[2][j] for g in G], [g[3] for g in G]
def intervals(m, st, prior=None):  # -> [(name, value, {level: (low, high)})], exact?     prior None: the one of the score
    G, icept, exact = given(m, st, prior or m.P.g); names = ["intercept"] + [f"coefficient of {M.show(e)}" for e in st.trees] + [f"constant {i + 1} in {M.show(e)}" for e in st.trees for i in range(M.nth(e))]
    return [(n, float(np.dot(*part(G, i)[:2]) / sum(g[0] for g in G)), ends(part(G, i))) for i, n in enumerate(names) if i or icept], exact
form = lambda e: repr(M.skel(e))  # rounded and free constants: one form
def shares(states):  # -> weights, {equation form: share}, {term: share}, {input: share}
    lp = np.array([s.lp for s in states]); w = np.exp(lp - logsumexp(lp)); G, T, I = {}, {}, {}; ins = lambda e: {e[1]} if e[0] == "x" else set().union(*map(ins, M.kids(e)))
    for s, a in zip(states, w):
        F = tuple(sorted(map(form, s.trees)))
        for D, keys in ((G, [(s.top, F)]), (T, {(s.top, f) for f in F}), (I, set().union(*map(ins, s.trees)))):
            for k in keys: D[k] = D.get(k, 0.) + a
    return w, G, T, I
def averaged(m, states, w, top, tree, prior=None):  # coefficient of `tree` given that the term is in, over the found equations with the same output
    P = [[], [], [], []]
    for s, a in zip(states, w):
        if s.top == top and a > 1e-3 * w.max() and any(form(e) == form(tree) for e in s.trees):
            G, _, _ = given(m, s, prior or m.P.g)
            for k, e in enumerate(s.trees):
                if form(e) == form(tree): q = part(G, 1 + k); P[0] += [a * x for x in q[0]]; [P[i].extend(q[i]) for i in (1, 2, 3)]
    return ends(P)
def text(m, st, states):  # st: the reported equation; states: the scored equations that are finite on the box
    w, G, T, I = shares(states); g = np.sort(np.array(list(G.values())))[::-1]; n = int(np.searchsorted(np.cumsum(g), .95 - 1e-12)) + 1; Q, exact = intervals(m, st); own = G.get((st.top, tuple(sorted(map(form, st.trees)))), 0.); it = {f"coefficient of {M.show(e)}": e for e in st.trees}; pc = lambda x: ">99%" if x > .99 else "<1%" if x < .01 else f"{x:.0%}"; f = lambda z: f"{z[0]:.4g} to {z[1]:.4g}"
    L = [f"Among the {len(G)} equations found: {n} hold 95% of the probability; this one {pc(own)}. Equations not found are not counted.", f"| {'exact' if exact else 'approximate (Laplace)'}, if this equation is right | centre | 80% | 95% | term in the equation | 95% over all found equations with the term |", "|---|---|---|---|---|---|"]
    for name, c, E in Q: e = it.get(name); L.append(f"| {name} | {c:.4g} | {f(E[.8])} | {f(E[.95])} | " + (f"{pc(T.get((st.top, form(e)), 0.))} | {f(averaged(m, states, w, st.top, e)[.95]) if (st.top, form(e)) in T else '-'} |" if e else "- | - |"))
    if m.noise == "normal" and not st.top: L += ["The intervals hold if the model is right. After choosing the equation, 95% intervals held the true value in 88 to 94% of cases on simulated data that follow the model, in 78 to 84% on data that do not (other noise, many small effects).",
                                                 "Shares of terms below 80% run low (stated 34%, true 56%); on data that do not follow the model high shares run high (stated 98%, true 82%). (notes/coverage.md)"]
    if any(map(M.nth, st.trees)) or st.top and m.noise == "normal": L += ["This equation has a free constant inside a term or an exp output: its share depends on a choice of prior and can be far off (exact .39 instead of .87, .97 instead of .65 in two reference cases, notes/theory.md)."]
    used = sorted(I.items(), key=lambda z: -z[1]); return "\n".join(L + ["Inputs: " + ", ".join(f"x{j + 1} {pc(a)}" for j, a in used if a >= .05)])
