"""Post-fit filter (ideas.md E1): report the best-scored structure whose mean is defined and bounded on a declared wider input box, by interval arithmetic
\\cite{keijzer2003interval,kronberger2022shape}. graph_eml.py unchanged; the posterior and the search are unchanged, only the reported state.
Box, from the training inputs only: [lo - W r, hi + W r] per input, r = hi - lo, W = 1/2. An input of one sign keeps it: lo > 0 -> lower end max(lo - W r, lo / 2), lo = 0 -> 0 (mirrored for hi <= 0).
Rule: pass iff the interval of mu over the box is finite and |mu - mean(y)| <= CAP sd(y) there (y = training targets). CAP = inf is the bare "undefined or unbounded" rule."""
import numpy as np, graph_eml as G
W = .5
def box(X):
    lo, hi = X.min(0), X.max(0); r = W * (hi - lo)
    return np.where(lo >= 0, np.maximum(lo - r, lo / 2), lo - r), np.where(hi <= 0, np.minimum(hi + r, hi / 2), hi + r)
def ival(e, lo, hi):  # frozen tree (constants inside) -> [min, max]; nan = undefined somewhere on the box (sticky)
    o = e[0]; iv = lambda c: ival(c, lo, hi); S = lambda *v: np.array([np.min(v), np.max(v)])
    if o in ("x", "1"): return np.array([lo[e[1]], hi[e[1]]]) if o == "x" else np.ones(2)
    a = iv(e[1])
    if o in ("sc", "sh"): return S(*(float(e[2]) * a)) if o == "sc" else float(e[2]) + a
    if o in ("inv", "sq"): zero = a[0] <= 0 <= a[1]; return S(*(a * a), *([0.] if zero else [])) if o == "sq" else a * np.nan if zero else S(*(1 / a))
    if o in ("sin", "cos"): k = a / np.pi - (o == "sin") / 2; n = np.ceil(k[0]) + np.arange(2); return S(*G.U[o](a), *np.where(np.isnan(k[1]), np.nan, np.cos(np.pi * (n % 2)))[~(n > k[1])])  # extrema at pi (n + 1/2) or pi n
    if o in G.U: return S(*G.U[o](a))  # monotone: exp, ln, sqrt, cube, neg (ln / sqrt of a negative end: nan)
    b = iv(e[2]); return a + b if o == "add" else a - b[::-1] if o == "sub" else S(*np.outer(a, b).ravel()) if o == "mul" else a * np.nan if o == "div" and b[0] <= 0 <= b[1] else S(*np.divide.outer(a, b).ravel()) if o == "div" else np.exp(a) - np.log(b[::-1])
def mean_ival(st, lo, hi):
    K = len(st.trees); eta = st.v[0] + sum([np.sort(b * ival(G.frz(e, iter(th)), lo, hi)) for b, (e, th) in zip(st.v[1:1 + K], st.items())], np.zeros(2)); return np.exp(eta) if st.top else eta
def passes(st, B, y, cap): m = mean_ival(st, *B); return bool(np.isfinite(m).all() and np.abs(m - y.mean()).max() <= cap * y.std())
def pick(m, st, B, y, cap):  # the reported state if it passes, else the best-scored one that does
    return next(s for s in [st] + sorted([s for s in m.cache.values() if np.isfinite(s.lp)], key=lambda s: -s.lp) if passes(s, B, y, cap))
