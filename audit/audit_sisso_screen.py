"""SISSO++ screen 150 instead of 100 on new random laws (rand_rand seeds 3000+, not in the grid; positive inputs, 1 < p < 50: the only place where the runner uses 100).
Rule fixed before the run: 150 wins if it has the truth among its models more often (sign test p < 0.05) and finishes in 120 reference seconds wherever 100 does.  cd grid-linear checkout; REF=conda python; python audit_sisso_screen.py K/N FIRST LAST"""
import os, sys, json, subprocess, tempfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.getcwd()]
import audit_cells as A, numpy as np, sympy as sp, bench_rand as BR
k, n = map(int, sys.argv[1].split("/"))
for seed in range(*map(int, sys.argv[2:4]))[k::n]:
    D = BR.sim_rand(seed); X, y, Xc, fc = D["X"], D["y"], D["Xt"], np.asarray(D["ft"], float)
    if X.min() <= 0 or not 1 < X.shape[1] < 50: continue
    f = A.rand_truth("rand_rand", seed); xs = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if min(X.min(), Xc.min()) > 0 else {"real": True})); os.chdir(tempfile.mkdtemp()); np.save("X.npy", X); np.save("y.npy", y); o = dict(seed=seed, fam=D["meta"]["fam"], N=len(y), p=X.shape[1])
    for s in (150, 100):
        t = subprocess.run(["timeout", "240", os.environ["REF"], f"{H}/sisso_sis.py", "X.npy", "y.npy", str(s), "1"], capture_output=True, text=True).stdout; d = json.loads(t.split("OUT ")[1]) if "OUT " in t else None
        J = [A.judge(sp.sympify(e, locals={v.name: v for v in xs}), xs, X, y, f, Xc, fc) for e in d["exprs"]] if d else []; o[str(s)] = dict(secs=d and round(d["secs"], 1), right=any(j["match"] and not j["junk"] and j["near"] for j in J), form=any(j["match"] for j in J))
    print(json.dumps(o), flush=True)
