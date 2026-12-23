"""The cheap surface: 1,024 Sobol points and the present prior, the saved states ranked again (opt_prior.py), first states graded once each.   python opt_cheap.py family OUT.pkl DIR .. | laws|near OUT.pkl DIR (near: SYN as in opt_run.py) | report FAMILY.pkl [LAWS.pkl]     GA = checkout of grid-audit, NP
OUT: U (points; row 0 the present prior), seeds, pick (point x set: index of the state), and per point x set: err, right, false (symbolic), cell."""
import os, sys, json, glob, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "1"; GA = os.environ["GA"]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, GA + "/audit", GA]
import numpy as np, model, infer, bench_unified, decide, opt_prior as O, opt_run as R, family as F; assert model.__file__.startswith(HERE); from multiprocessing import Pool
U = np.vstack([O.UNOW, O.points(1024)]); A = dict(err=.01, right=.03)
def one(a):
    kind, f = a; import bench_unified as B, decide as DE, family_grade as G; z = pickle.load(open(f, "rb")); s = z["seed"]; D = F.draw(s) if kind == "family" else R.near(s) if kind == "near" else R.law(s); m = infer.Model(D["X"], D["y"], z["noise"]); q = O.Set(z, m.N, m.p, m.c0); pick = np.array([0] + [q.best(O.knobs(u)) for u in U[1:]]); g = {}
    for i in set(pick.tolist()):
        st = model.State(*z["states"][i])
        if kind == "family": h = G.grade(DE.eq(st, m.p, D["X"]), D); g[i] = h["mse_in"], h["right"], h["false_sym"], h["mild_found"], len(st.trees), h["mse_ex"]
        else: g[i] = R.capped(B.pred(st, D["Xt"]), D["ft"]), B.check(dict(st=st, m=m), D["Xt"], D["ft"], 1e-6)[0], 0, 0, len(st.trees), R.capped(B.pred(st, D["Xe"]), D["fe"])
    return s, D["meta"]["cell"] if kind == "family" else kind, pick, np.array([g[i] for i in pick], float), len(g), len(z["states"])
def make(kind, out, *dirs):
    with Pool(int(os.environ.get("NP", 1))) as P: Q = P.map(one, [(kind, f) for d in dirs for f in sorted(glob.glob(d + "/*.pkl"))], chunksize=1)
    v = np.array([q[3] for q in Q]).transpose(1, 0, 2); pickle.dump(dict(U=U, seeds=[q[0] for q in Q], cell=np.array([q[1] for q in Q]), pick=np.array([q[2] for q in Q]).T, err=v[..., 0], right=v[..., 1], false=v[..., 2], mild=v[..., 3], K=v[..., 4], ex=v[..., 5]), open(out, "wb")); print(len(Q), "sets; states graded", sum(q[4] for q in Q), "| last saved state chosen somewhere in", sum(q[2].max() == q[5] - 1 for q in Q), "sets")
def value(z): d = (z["err"][0] - z["err"]) / A["err"] + (z["right"] - z["right"][0]) / A["right"]; return d.mean(1), d.var(1, ddof=1) / d.shape[1]  # J per point and its noise (over data sets)
if __name__ == "__main__" and sys.argv[1] != "report": make(*sys.argv[1:])
