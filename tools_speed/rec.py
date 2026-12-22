# record fit calls (noise, top, trees, th0, lev, secs) of a run: python rec.py CODE problem limit out.pkl
import sys, os, signal, time, pickle, numpy as np
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
code, name, lim, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, os.getcwd()); import srbench as S
sys.path.insert(0, code); import bench_unified as U, graph_eml as G
X, y, *_ = S.load(name, float(os.environ.get("NOISE", 0)), 0); F = []; f0 = G.Model.fit
def fit(s, top, trees, th0, tol=1e-9):
    t = time.time(); r = f0(s, top, trees, th0, tol); F.append((s.noise, top, trees, np.array(th0, float), r[0], time.time() - t)); return r
G.Model.fit = fit
def dump(*a): pickle.dump(dict(name=name, F=F), open(out, "wb")); os._exit(0)
signal.signal(signal.SIGALRM, dump); signal.alarm(lim); U.fit(X, y, "normal"); dump()
