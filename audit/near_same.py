"""Do two versions of near.py write the same note?  Each open set is fitted once (new checkout; infer.py and model.py are those of final-v3) and both versions then judge the same finished fit without a time limit.  usage: near_same.py NEW_CHECKOUT FOLDER_WITH_near_old.py OUT K/N BUDGET FILE.npz .."""
import sys, os, json; new, old, out, sh, B = sys.argv[1:6]; F = [os.path.abspath(f) for f in sys.argv[6:]]; out = open(os.path.abspath(out), "a"); sys.path[:0] = [new, old]; os.chdir(new); import numpy as np, bench_unified as U, near, near_old; k, n = map(int, sh.split("/")); INF = float("inf")
assert near.__file__.startswith(new) and hasattr(near, "slope") and not hasattr(near_old, "slope")
for f, s in [(f, q[:-2]) for f in F for q in np.load(f).files if q.endswith("_X")][k::n]:
    Z = np.load(f); r = U.fit(Z[f"{s}_X"], Z[f"{s}_y"], "normal", budget=float(B), seed=int(s)); d = r[1]
    if d["st"].top: continue
    m, st, st0 = d["m"], d["st"], d["st0"]; a = near_old.text(near_old.note(m, st, INF, [])); b = near.text(near.note(m, st, INF, [], st0)); out.write(json.dumps(dict(seed=int(s), same=a == b, lines=len(b), old=a, new=b, terms=len(st.trees), dropped=bool(st.v[0] == 0))) + "\n"); out.flush()
