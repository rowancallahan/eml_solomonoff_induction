"""The same real set with its columns in other units: same equation? base, then (1) the widest column x 1000, (2) the narrowest / 1000, (3) every column x 10^u, u uniform in -3..3 (seed 0).
If the equation changes: `missed` = the equation of the base units, scored in the new units, beats the answer by > 1 nat (a fault of the search); else the model prefers another one there (x1 + x5 inside a function has no meaning free of units).
usage: WT= RCV= python diag/units.py NAME CODEDIR SET F [control]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np; name, code, n, F = *sys.argv[1:4], float(sys.argv[4]); sys.path[0] = code; import bench_unified as U, infer as I, model as M; assert I.__file__.startswith(code + "/"); np.seterr(all="ignore")
os.chdir(os.environ["WT"] + "/new"); sys.path += [os.getcwd(), os.environ["RCV"]]; import real_cv as C; X, y, Z, z = C.split(n, "f0"); sd, one = X.std(0), np.ones(X.shape[1]); w, s = one.copy(), one.copy(); w[np.argmax(sd)] = 1e3; s[np.argmin(sd)] = 1e-3; base = None
V = {"base": (one, 0, 1), "wide": (w, 0, 1), "narrow": (s, 0, 1), "all": (10 ** np.random.default_rng(0).uniform(-3, 3, len(one)), 0, 1)} if len(sys.argv) < 6 else {"base2": (one, 0, 1), "seed 1, time x 1.25": (one, 1, 1.25), "seed 2, time x .8": (one, 2, .8), "seed 3": (one, 3, 1)}  # 6th argument: the control, same units
for v, (k, seed, B) in V.items():
    t = time.time(); d = U.fit(X * k, y, "normal", budget=.92 * 120 * F * B, seed=seed, max_gb=8)[1]; secs = (time.time() - t) / F; st = d["st0"]; r = dict(arm=name, set=n, units=v, secs=round(secs, 1), noise=d["noise"], lp=st.lp, key=U.key(st), err=float(np.mean((U.pred(d["st"], Z * k) - z) ** 2) / np.mean((z - y.mean()) ** 2)))
    if base is None: base = d["noise"], st, r["key"]
    else:
        m = I.Model(X * k, y, base[0]); q = m.score(base[1].top, base[1].trees); ok = bool(np.isfinite(q.lp) and m.finite([q])); r |= dict(same=r["key"] == base[2], lp_base=q.lp if ok else None, missed=bool(r["key"] != base[2] and ok and q.lp > st.lp + 1))
    print(json.dumps(r, default=lambda o: o.item()), flush=True)
