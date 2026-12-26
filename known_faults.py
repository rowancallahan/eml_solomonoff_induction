"""The four known faults of the current version (notes/theory.md, "Known faults"), reproduced.   python known_faults.py
The asserts hold while the faults are there: after a repair this script must stop."""
import numpy as np, model as M
x, y1 = ("x", 0), ("x", 1); T = [(("add", ("div", y1, x), ("mul", x, y1)),), (("div", y1, x), ("mul", x, y1)), (y1,)]; n = 0; gap = []
for s in range(40):  # 1: Poisson counts, exp truth, linear output
    r = np.random.default_rng(s); X = r.uniform(.2, 3, (60, 2)); m = M.Model(X, r.poisson(np.exp(.5 * X[:, 0] - .8 * X[:, 1] + .5)) * 1., "poisson"); rr = m.res(0, np.full(60, m.y.mean()))
    for t in T:
        l, v, _ = m.fit(0, t, np.array([])); low = m.lev(rr @ rr, len(t)); assert np.isfinite(low)  # low: the same equation with all b = 0, a = mean(y): a valid fit
        if l == -np.inf: assert (m.design(t, []) @ v).min() < 0; n += 1; gap.append(low - m.score(0, ()).lev)
assert n > 0; print(f"1 negative mean: {n} of {40 * len(T)} equations get probability 0 (made to provoke it); with b = 0 they would lose only {-min(gap):.1f} nats or less against the empty equation")
r = np.random.default_rng(0); X = r.uniform(1, 3, (60, 2)); m = M.Model(X, 5 + r.normal(size=60)); a, b = m.score(0, ()), m.score(1, ()); assert abs(a.lev - b.lev) < 1e-6 and np.isfinite(b.lp)
print(f"2 a constant counted twice: no term with linear and with exp output have the same evidence; prior {np.exp(a.lpr):.2f} and {np.exp(b.lpr):.2f}, both counted")
p, q = m.score(0, (("ln", x),)), m.score(0, (("ln", ("sqrt", x)),)); assert abs(p.lev - q.lev) < 1e-6 and p.lpr > q.lpr
print(f"3 one function, two prices: ln(sqrt(x1)) and ln(x1) have the same evidence; the longer form is {p.lpr - q.lpr:.1f} nats dearer. Whoever scores only the longer form states too small a share")
r = np.random.default_rng(237); X = r.uniform(.5, 3, (40, 1)); y = (2 + .3 * np.exp(.12 * X[:, 0])) * np.exp(.2 * r.normal(size=40)); m = M.Model(X, y, "lognormal"); t = (("exp", ("sc", x)),); st = m.score(0, t); l = m.fit(0, t, np.array([-.5]))[0]; assert st.lev == -np.inf and np.isfinite(l)
print(f"4 flat corner: a + b exp(c x1) gets probability 0 from its 4 starts c = {', '.join('%.2f' % m.init(t[0], k)[0] for k in range(4))}; from c = -.5 the fit is valid, {l - m.score(0, ()).lev:.1f} nats against the empty equation")
