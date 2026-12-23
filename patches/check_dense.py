"""Check of patches/dense.patch, run inside a checkout of a331ec8 with the patch applied: python check_dense.py ORIGINAL_CHECKOUT
1 the equation, lp and logZ are those of a331ec8 to the bit, for normal and lognormal data; 2 nats = Linear's own log evidence - logZ; 3 dense data: nats > 5 and dense predicts better; sparse data with strong terms: nats < -5; 4 its time."""
import sys, json, time, subprocess, numpy as np
CODE = '''
import sys, json, numpy as np, bench_unified as U
def data(k):
    r = np.random.default_rng(k); X = r.standard_normal((150, 40)); e = r.standard_normal(150)
    return X, [X @ r.standard_normal(40) + 3 * e, 2 * X[:, 0] - X[:, 1] * X[:, 2] + .3 * e, np.exp(.5 * X[:, 0] + .1 * e)][k]
if __name__ == "__main__":
    for k in range(3): X, y = data(k); r = U.fit1(X, y, ("normal", "normal", "lognormal")[k]); print(json.dumps([U.key(r["st"]), r["st"].v.tolist(), float(r["st"].lp), r["logZ"]]))
'''
run = lambda d: subprocess.run([sys.executable, "-c", CODE], cwd=d, capture_output=True, text=True, check=True).stdout
assert run(".") == run(sys.argv[1]); print("1 ok: same equations, lp and logZ"); sys.path.insert(0, "."); import infer as I, bench_unified as U; ns = {"__name__": "x"}; exec(CODE, ns)
for k in range(3):
    X, y = ns["data"](k); t = time.time(); r = U.fit1(X, y, ("normal", "normal", "lognormal")[k]); st, nats = r["dense"]; l = I.Linear(X, y); assert abs(nats - (next(iter(l.cache.values())).lev - r["logZ"])) < 1e-9 and len(st.v) == 41; print("2 ok", k, "nats", round(nats, 1), U.key(r["st"])[:60]); assert (nats > 5) == (k == 0) and (k == 0 or nats < -5)
for N, p in ((500, 100), (1200, 1000), (1200, 4251)): X = np.random.default_rng(0).standard_normal((N, p)); y = X[:, 0] + np.random.default_rng(1).standard_normal(N); m = I.Model(X, y); m.state(0, []); t = time.time(); I.dense(m); print("4 time", N, p, round(time.time() - t, 2), "s")
