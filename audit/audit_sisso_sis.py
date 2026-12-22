"""Does a wider screen repair the losses caused by sin/cos?  fair_term laws, fresh noise seeds 50 and 51 (not in the grid): is the truth one of the three models?  cd grid-linear checkout; REF=conda python; python audit_sisso_sis.py K/N SCREEN,RESIDUALS ...   (seed 50: 100,1 100,10 200,1, then 150,1; seed 51 to confirm)"""
import os, sys, json, subprocess, tempfile; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A, numpy as np, sympy as sp, bench_classic as BC; from rand_like import box_data, RMS
H = os.path.dirname(os.path.abspath(__file__)); k, n = map(int, sys.argv[1].split("/")); L = ["spring k x^2/2", "kinetic m v^2/2", "gravity G m1 m2/r^2", "ideal gas n R T/V", "x^2 + y^2", "potential m g h", "grav. potential G M m/r", "Doppler f0 c/(c - v)"]
for c, sd in [(c, sd) for sd in (50, 51) for c in L][k::n]:
    f0, box = BC.T[c][1:]; lo, hi = np.array(box, float).T; Z = np.random.default_rng(12345).uniform(lo, hi, (20000, len(box))); f = lambda X: f0(*X.T) + f0(*Z.T).std() / Z[:, 0].std() * X[:, 0]; X, y, Xc, fc = box_data(f, box, RMS(.05), seed=sd)
    xs = sp.symbols(f"x1:{X.shape[1] + 1}", positive=True); os.chdir(tempfile.mkdtemp()); np.save("X.npy", X); np.save("y.npy", y)
    for S, R in [tuple(map(int, a.split(","))) for a in sys.argv[2:]]:
        o = subprocess.run([os.environ["REF"], f"{H}/sisso_sis.py", "X.npy", "y.npy", str(S), str(R)], capture_output=True, text=True, check=True).stdout; o = json.loads(o.split("OUT ")[1]); J = [A.judge(sp.sympify(e, locals={v.name: v for v in xs}), xs, X, y, f(X), Xc, fc) for e in o["exprs"]]
        print(json.dumps(dict(case=c, seed=sd, sis=S, res=R, secs=round(o["secs"], 1), right=[bool(j["match"] and not j["junk"] and j["near"]) for j in J], form=[j["match"] for j in J])), flush=True)
