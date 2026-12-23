"""Check of patches/dense2.patch (a331ec8 + dense state under the noise model of each fit), run inside a patched checkout: python check_dense2.py ORIGINAL_CHECKOUT
1 equations, constants, lp and logZ of fit are those of a331ec8 to the bit; 2 dense evidence = Linear on y, or on ln y minus the sum of ln y; 3 fit's nats = best dense - best logZ; 4 dense on the log scale: found, and its prediction is better; 5 Poisson runs."""
import sys, json, subprocess, numpy as np
CODE = '''
import json, numpy as np, bench_unified as U
def data(k):
    r = np.random.default_rng(k); X = r.standard_normal((150, 40)); e = r.standard_normal(150); d = X @ r.standard_normal(40) / 6
    return X, [d * 6 + 3 * e, np.exp(.5 * X[:, 0] + .1 * e), np.exp(d + .4 * e)][k]
if __name__ == "__main__":
    for k in range(3):
        for r in U.fit(*data(k), "normal"): print(json.dumps([U.key(r["st"]), r["noise"], r["st"].v.tolist(), float(r["st"].lp), r["logZ"]]))
'''
run = lambda d: subprocess.run([sys.executable, "-c", CODE], cwd=d, capture_output=True, text=True, check=True).stdout
assert run(".") == run(sys.argv[1]); print("1 ok"); sys.path.insert(0, "."); import infer as I, bench_unified as U; ns = {"__name__": "x"}; exec(CODE, ns); lev = lambda X, y: next(iter(I.Linear(X, y).cache.values())).lev
for k in range(3):
    X, y = ns["data"](k); a, b = U.fit(X, y, "normal"); st, nats = b["dense"]; L = [lev(X, y)] + ([lev(X, np.log(y)) - np.log(y).sum()] if y.min() > 0 else []); assert abs(st.lev - max(L)) < 1e-9 and st.top == int(np.argmax(L)) and abs(nats - (max(L) - b["logZ"])) < 1e-9 and b["logZ"] >= a["logZ"]
    e = lambda s: float(np.mean((np.log(np.maximum(U.pred(s, X), 1e-9)) - np.log(y)) ** 2)) if y.min() > 0 else float(np.mean((U.pred(s, X) - y) ** 2)); print("2, 3 ok", k, "top", st.top, "nats", round(nats, 1), "fit error dense / equation", round(e(st), 3), round(e(b["st"]), 3)); assert (nats > 5) == (k != 1) and (k != 2 or st.top == 1 and e(st) < e(b["st"]))
X = np.random.default_rng(0).uniform(.5, 2, (80, 3)); r = U.fit(X, np.random.default_rng(1).poisson(np.exp(X[:, 0])).astype(float), "poisson")[1]; assert r["dense"] is None; print("5 ok")
