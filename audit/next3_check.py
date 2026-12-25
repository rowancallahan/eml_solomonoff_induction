"""main_next3.patch: fit = answer of every set to the last digit (to compare two versions); near = the note against the confirmed near.py (folder of near_old.py as argument) on the same model, that the note leaves the model alone, and that it ends by any clock.
usage, in the folder of the code: python next3_check.py fit|near OUT K/N [FOLDER]"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import sys, time, json, numpy as np; sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]; import bench_unified as U, family as F
what, out, kn = sys.argv[1:4]; k, n = map(int, kn.split("/")); f = open(out, "w"); r = np.random.default_rng(77)
def corr(i):  # few rows, 2 inputs, a noisy copy of each, an exact copy and a constant one: many near ties
    g = np.random.default_rng(i); Z = g.uniform(.5, 4, (60, 2)); X = np.c_[Z, Z + .25 * g.standard_normal((60, 2)), Z[:, 0], np.full(60, 2.)].clip(.1); return X, [np.sqrt(X[:, 0]), X[:, 0] * X[:, 1], np.log(X[:, 0]) + X[:, 1], X[:, 0] + X[:, 1]][i % 4] + .4 * g.standard_normal(60) - 4 * (i % 4 != 3)  # y <= 0 somewhere: one noise model
L = [("family", s) for s in range(811_300, 811_306)] + [("corr", i) for i in range(24)]; L = [q for q in L if q[0] in os.environ.get("KIND", "family corr").split()]
for kind, s in L[k::n]:
    if kind == "family": D = F.draw(s); X, y = D["X"], D["y"]
    else: X, y = corr(s)
    q = U.fit(X, y, "normal", seed=1, budget=1e6)[1]; st, m = q["st"], q["m"]; a = [kind, s, float(st.lp), repr(st.trees), st.v.tolist(), q["logZ"], q["n_scored"], len(m.cache)]
    if what == "near" and q["noise"] == "normal" and not st.top:
        sys.path.append(sys.argv[4]); import near, near_old as O; c = {z: (x.lp, x.v.tobytes() if x.v is not None else None) for z, x in m.cache.items()}; new, old = near.text(near.note(m, st)), O.text(O.note(m, st)); t = time.time(); near.note(m, st); full = time.time() - t; assert new == old == q["near"], (new, old); assert c == {z: (x.lp, x.v.tobytes() if x.v is not None else None) for z, x in m.cache.items()}, "the note changed the model"
        over = 0
        for u in r.uniform(0, 1.1, 12): left = []; e = time.time() + u * full; w = near.text(near.note(m, st, e, left)); over = max(over, time.time() - e); assert set(w[:-1]) <= set(old[:-1]) and len(w[:-1]) + len(left) <= len(st.trees), (w, old, left)
        a += [len(new), round(full, 3), round(over, 3), new[:1]]
    f.write(json.dumps(a) + "\n"); f.flush()
