"""Statements about the posterior, made from the scored equations; the search, the scores and the reported equation are not touched (notes/theory.md, "What the output says").
given(m, st): posterior of the numbers v = (intercept, coefficients, free constants) of one equation: Student t with centre, covariance scale and degrees of freedom.  EXACT for normal noise with linear output (or ln y with exp output) and no free constant:
  b | y ~ t_nu(q b^, q S / nu (Z'Z)^-1),  q = g / (1 + g), g = N,  S = rss + (tss - rss) / (1 + g),  nu = N - 1 with an intercept (Z centred, tss around the mean), N without;  intercept: the same integral, flat prior.
  Otherwise LAPLACE: the same formula for the model linearised at the fit; Poisson: normal, inverse information.
averaged(..): given that a term is in the equation, the mixture of these over the scored equations that hold it.  groups, terms, inputs: shares AMONG THE EQUATIONS FOUND; equations never scored are not counted."""
import numpy as np, model as M; from scipy.special import stdtr, stdtrit, ndtri, logsumexp; from scipy.optimize import brentq
LEVELS = (.8, .95)
def jac(m, st):  # d (fitted value in the space of the residuals) / d v
    K, v = len(st.trees), st.v; D = m.design(st.trees, v[1 + K:]); c, th = v[:1 + K], v[1 + K:]; eta = D @ c; h = 1e-6 * (1 + np.abs(eta)); g = -(m.res(st.top, eta + h) - m.res(st.top, eta - h)) / (2 * h); J = [g[:, None] * D]
    for i in range(len(th)): d = np.zeros(len(th)); d[i] = 1e-5 * (1 + abs(th[i])); J.append((g * ((m.design(st.trees, th + d) - m.design(st.trees, th - d)) @ c) / (2 * d[i]))[:, None])
    return np.hstack(J), m.res(st.top, eta)
def given(m, st, flat=False):  # flat: coefficients with a flat prior instead (g -> infinity): centre = the fit, S = rss, nu = N - all fitted numbers: the classical interval
    K, icept = len(st.trees), bool(st.v[0] != 0 or st.top or not len(st.trees)); J, r = jac(m, st); J = J[:, not icept:]; n = np.linalg.norm(J, axis=0); C = np.linalg.inv((J / n).T @ (J / n)) / np.outer(n, n); at = np.array(st.v, float); exact = m.noise != "poisson" and not any(map(M.nth, st.trees)) and (m.noise, st.top) in (("normal", 0), ("lognormal", 1))
    if m.noise == "poisson": return at, C, np.inf, icept, False
    if flat: nu = m.N - J.shape[1]; return at, r @ r / nu * C, nu, icept, exact
    g = m.N; q = g / (1 + g); nu = m.N - icept; rss = r @ r; tss = m.zz if icept else m.z @ m.z; S = rss + (tss - rss) / (1 + g); V = q * C
    if icept: V[0, 0] += (1 - q) / n[0] ** 2
    if (m.noise, st.top) in (("normal", 0), ("lognormal", 1)): b = at[1:1 + K].copy(); at[1:1 + K] = q * b; at[0] += (m.design(st.trees, st.v[1 + K:])[:, 1:].mean(0) @ b) * (1 - q) if icept else 0.
    return at, S / nu * V, nu, icept, exact
def ends(at, sd, nu, level): return at + np.outer((-1, 1), sd * (stdtrit(nu, (1 + level) / 2) if np.isfinite(nu) else ndtri((1 + level) / 2)))
def intervals(m, st, flat=False):  # -> [(name, value, {level: (low, high)})], exact?
    at, C, nu, icept, exact = given(m, st, flat); K = len(st.trees); sd = np.sqrt(np.diag(C)); sd = sd if icept else np.r_[0., sd]; E = {l: ends(at, sd, nu, l) for l in LEVELS}
    names = ["intercept"] + [f"coefficient of {M.show(e)}" for e in st.trees] + [f"constant {i + 1} in {M.show(e)}" for e in st.trees for i in range(M.nth(e))]; return [(n, float(at[i]), {l: tuple(map(float, E[l][:, i])) for l in LEVELS}) for i, n in enumerate(names) if i or icept], exact
form = lambda e: repr(M.skel(e))  # rounded and free constants: one form
def shares(states):  # -> weights, {equation form: share}, {term: share}, {input: share}
    lp = np.array([s.lp for s in states]); w = np.exp(lp - logsumexp(lp)); G, T, I = {}, {}, {}; ins = lambda e: {e[1]} if e[0] == "x" else set().union(*map(ins, M.kids(e)))
    for s, a in zip(states, w):
        F = tuple(sorted(map(form, s.trees)))
        for D, keys in ((G, [(s.top, F)]), (T, {(s.top, f) for f in F}), (I, set().union(*map(ins, s.trees)))):
            for k in keys: D[k] = D.get(k, 0.) + a
    return w, G, T, I
def averaged(m, states, w, top, tree):  # coefficient of `tree` given that the term is in, over the found equations with the same output
    P = []
    for s, a in zip(states, w):
        if s.top == top and a > 1e-4 * w.max():
            for k, e in enumerate(s.trees):
                if form(e) == form(tree): at, C, nu, icept, _ = given(m, s); i = k + icept; P.append((a, at[1 + k], np.sqrt(C[i, i]), nu))
    a, c, sd, nu = map(np.array, zip(*P)); a = a / a.sum(); cdf = lambda x: a @ stdtr(np.minimum(nu, 1e9), (x - c) / sd); lo, hi = (c - 60 * sd).min(), (c + 60 * sd).max(); return {l: tuple(brentq(lambda x: cdf(x) - p, lo, hi) for p in ((1 - l) / 2, (1 + l) / 2)) for l in LEVELS}
def text(m, st, states):  # st: the reported equation; states: the scored equations that are finite on the box
    w, G, T, I = shares(states); g = np.sort(np.array(list(G.values())))[::-1]; n = int(np.searchsorted(np.cumsum(g), .95 - 1e-12)) + 1; Q, exact = intervals(m, st); own = G.get((st.top, tuple(sorted(map(form, st.trees)))), 0.); it = {f"coefficient of {M.show(e)}": e for e in st.trees}; pc = lambda x: ">99%" if x > .99 else "<1%" if x < .01 else f"{x:.0%}"; f = lambda z: f"{z[0]:.4g} to {z[1]:.4g}"
    L = [f"Among the {len(G)} equations found: {n} hold 95% of the probability; this one {pc(own)}. Equations not found are not counted.", f"| {'exact' if exact else 'approximate (Laplace)'}, if this equation is right | centre | 80% | 95% | term in the equation | 95% over all found equations with the term |", "|---|---|---|---|---|---|"]
    for name, c, E in Q: e = it.get(name); L.append(f"| {name} | {c:.4g} | {f(E[.8])} | {f(E[.95])} | " + (f"{pc(T.get((st.top, form(e)), 0.))} | {f(averaged(m, states, w, st.top, e)[.95]) if (st.top, form(e)) in T else '-'} |" if e else "- | - |"))
    used = sorted(I.items(), key=lambda z: -z[1]); return "\n".join(L + ["Inputs: " + ", ".join(f"x{j + 1} {pc(a)}" for j, a in used if a >= .05)])
