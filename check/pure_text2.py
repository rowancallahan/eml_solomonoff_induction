"""Part 4a, second round: theory_pure.md c84c5d2.  Networks of the words rebuilt from the page (values, nodes, bits), and the three evidence formulas with their constants.  Seeds 7440010-7440019."""
import os, sys, math, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import blind as B, model as M
W = lambda rpn: lambda a="a", b="b": rpn.replace("a", "<").replace("b", ">").replace("<", a).replace(">", b)
exp, ln, sub, neg, mul, div, inv = map(W, ("a1E", "11aE1EE", "11aE1EEb1EE", "111a1EEE1EE11E1EE", "1111bEE1EEaE1EE1E", "111bEE1EE1aE1EE1E", "111aEE1EE11E1EE1E"))
add = lambda a="a", b="b": sub(a, neg(b)); sq = lambda a="a": mul(a, a); cube = lambda a="a": mul(a, sq(a)); m1 = "11111EEE1EE11E1EE"; two = sub("1", m1); root = lambda a="a": exp(div(ln(a), two)); I = neg(exp(div(ln(m1), two)))
e = lambda a: exp(mul(a, I)); sin = lambda a="a": div(sub(e(a), inv(e(a))), mul(two, I)); cos = lambda a="a": div(add(e(a), inv(e(a))), two)
def value(s, a, b):
    st = []
    for c in s:
        if c == "E": y, x = st.pop(), st.pop(); st.append(np.exp(x) - np.log(y))
        else: st.append({"a": a, "b": b, "1": 1.}[c] + 0j)
    assert len(st) == 1; return st[0]
PAGE = dict(exp=(1, 4, 9), ln=(3, 12, 26), sub=(5, 17, 36), mul=(8, 29, 62), div=(8, 29, 62), sq=(8, 29, 62), neg=(8, 32, 69), inv=(8, 32, 69), add=(13, 49, 105), cube=(16, 58, 123), root=(25, 100, 216), cos=(142, 565, 1222), sin=(183, 729, 1577))
T = dict(exp=np.exp, ln=np.log, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: a / b, sq=lambda a, b=0: a * a, neg=lambda a: -a, inv=lambda a: 1 / a, add=lambda a, b: a + b, cube=lambda a: a ** 3, root=np.sqrt, cos=np.cos, sin=np.sin)
print("| word | nodes, page | here | bits 3 / 100 inputs, page | here | largest error of the value |\n|---|---|---|---|---|---|")
for k, (n, b3, b100) in PAGE.items():
    s = globals()[k](); args = T[k].__code__.co_argcount if hasattr(T[k], "__code__") else 1; err = 0
    for x, y in ((.7, 1.3), (2.1, .4), (-1.1, 2.3), (.35, -1.7), (-2.4, -.6)):
        x += 0j; f = T[k](x, y + 0j) if args == 2 and k != "sq" else T[k](x); err = max(err, abs(value(s, x, y) - f) / (1 + abs(f)))
    bits = lambda p: s.count("E") + s.count("1") * (1 + math.log2(p + 1)); print("| %s | %d | %d | %d / %d | %.1f / %.1f | %.0e |" % (k, n, s.count("E"), b3, b100, bits(3), bits(100), err))
r = np.random.default_rng(7440010); X = r.uniform(.5, 3, (40, 2)); mu = np.exp(.5 + .4 * X[:, 0]); Y = dict(normal=mu + r.normal(size=40) * .2, lognormal=mu * np.exp(.2 * r.normal(size=40)), poisson=r.poisson(mu) * 1.); x0, x1 = ("x", 0), ("x", 1); lg = math.lgamma; worst = 0
for noise, y in Y.items():
    m = M.Model(X, y, noise); n = 40
    for S in ((), (x0,), (x0, ("ln", x1)), (("exp", ("c*", x0)),)):
        for top in (0, 1):
            K = len(S); d = K + sum(map(B.nfree, S)); t = np.log(y) if noise == "lognormal" else y; tss = B.deviance(t, np.full(n, t.mean()), noise); rss = B.fit(S, top, X, y, noise) if S else tss
            if noise == "poisson": l = -rss / 2 + sum((v * math.log(v) if v else 0) - v - lg(v + 1) for v in y) - (d + 1) / 2 * math.log(n)
            else: l = lg((n - 1) / 2) - (n - 1) / 2 * math.log(math.pi * tss) - math.log(n) / 2 + (n - 1 - d) / 2 * math.log1p(n) - (n - 1) / 2 * math.log1p(n * rss / tss) - (np.log(y).sum() if noise == "lognormal" else 0)
            tr = {"c*": "sc"}; q = tuple(sorted((("exp", ("sc", x0)) if B.nfree(z) else z for z in S), key=repr)); w = abs(l - m.score(top, q).lev); worst = max(worst, w)
            if w > 1e-5: print("differs by %.4f:" % w, noise, top, S)
print("evidence with its constants, 24 equations over the three noise models: largest difference %.1e nats" % worst)
