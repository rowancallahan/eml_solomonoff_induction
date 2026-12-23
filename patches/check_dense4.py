"""Check of patches/dense4.patch on the combined search candidate (search-additive be9cfad8, notes/combined.patch). In a checkout with both patches: python check_dense4.py CHECKOUT_WITH_COMBINED_ONLY
1 both results of fit are those of the candidate to the bit, with dense = 1, 1000 and 0; 2 the evidence is that of Linear on y, or on ln y minus the sum of ln y, the best of both; 3 the number is log(evidence / sum over graphs) + log(prior odds); 4 dense = 0: nothing computed, nothing said; 5 the line names the winner and its odds, the equation is always there and evaluates to the prediction; 6 Poisson runs. Env TOL (default 0, to the bit): largest difference allowed in 1, equations always equal."""
import os, sys, re, json, subprocess, numpy as np
CODE = '''
import sys, json, numpy as np, bench_unified as U
def data(k):
    r = np.random.default_rng(k); X = r.standard_normal((150, 40)); e = r.standard_normal(150); d = X @ r.standard_normal(40) / 6
    return X, [d * 6 + 3 * e, np.exp(.5 * X[:, 0] + .1 * e), np.exp(d + .4 * e)][k]
if __name__ == "__main__":
    for k in range(3):
        for r in U.fit(*data(k), "normal", **KW): print(json.dumps([U.key(r["st"]), r["noise"], r["st"].v.tolist(), float(r["st"].lp), r["logZ"], r["mass"], r["n_scored"]]), "|", r["dense"][1] if "dense" in r else None, "say" in r)
'''
run = lambda d, kw="{}": subprocess.run([sys.executable, "-c", CODE.replace("**KW", "**" + kw)], cwd=d, capture_output=True, text=True, check=True).stdout
O = [[l.rsplit(" | ", 1) for l in run(*a).splitlines()] for a in ((sys.argv[1],), (".",), (".", "dict(dense=1000.)"), (".", "dict(dense=0)"))]; J = [[json.loads(q) for q, _ in o] for o in O]; num = lambda o: np.array([x for r in o for x in (*r[2], *r[3:])]); gap = max(np.abs(num(o) - num(J[0])).max() for o in J); print("largest difference to the candidate:", gap); assert all([r[:2] for r in o] == [r[:2] for r in J[0]] for o in J) and gap <= float(os.environ.get("TOL", 0)); D = [[v.split() for _, v in o] for o in O]
assert all(v == ["None", "False"] for v in D[0] + D[3]) and all(q[1] == "True" and p in (q, ["None", "False"]) for o in D[1:3] for p, q in zip(o[::2], o[1::2])) and all(abs(float(q[0]) - float(p[0]) - np.log(1000)) < 1e-9 for p, q in zip(D[1][1::2], D[2][1::2]))  # the first result is the second one where a single noise model answers
print("1, 4 and the prior odds ok", D[1][1::2], flush=True); sys.path.insert(0, "."); import infer as I, bench_unified as U; ns = {"__name__": "x"}; exec(CODE.replace("**KW", ""), ns); lev = lambda X, y: next(iter(I.Linear(X, y).cache.values())).lev
F = {k: getattr(np, v) for k, v in dict(sin="sin", cos="cos", exp="exp", ln="log", sqrt="sqrt", add="add", mul="multiply", sub="subtract", div="divide", sq="square", neg="negative", inv="reciprocal").items()} | dict(cube=lambda a: a ** 3)
for k in range(3):
    X, y = ns["data"](k); a, b = U.fit(X, y, "normal"); s, n = b["dense"]; L = [lev(X, y)] + ([lev(X, np.log(y)) - np.log(y).sum()] if y.min() > 0 else []); assert abs(s.lev - max(L)) < 1e-9 and s.top == int(np.argmax(L)) and abs(n - (max(L) - b["logZ"])) < 1e-9
    q, t = b["say"].split("\n"); assert ("are favoured by the evidence over the best equation" in t) == ("A short law may still be true" in t) == (n > 0) == (k != 1) and (" on ln y" in t) == (n > 0 and s.top == 1); o = re.search(r"odds (more than 1,000|about \S+) : 1", t)[1]; assert (o[0] == "m") == (abs(n) > np.log(1000)) and (o[0] == "m" or abs(np.log(float(o[6:])) - abs(n)) < .06); v = eval(q.split("noise): ")[1], F | {f"x{j + 1}": X[:, j] for j in range(X.shape[1])}); assert np.allclose(v, U.pred(b["st"], X), rtol=5e-3, atol=5e-3 * y.std()); print("2, 3, 5 ok", k); print("   " + b["say"].replace("\n", "\n   ")[:900])
X = np.random.default_rng(0).uniform(.5, 2, (80, 3)); r = U.fit(X, np.random.default_rng(1).poisson(np.exp(X[:, 0])).astype(float), "poisson")[1]; assert "dense" not in r; print("6 ok")
