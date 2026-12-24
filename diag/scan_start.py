"""How often does the sine scan push the chains' state out of the first round of peel, and how is the time then shared among the starts?  Open development laws, main-next, one fit each, no grading.   CODE= BLOCK= GAUDIT=   python diag/scan_start.py SEED SECONDS"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.environ["CODE"]); import infer as I, bench_unified as U; assert I.__file__.startswith(os.environ["CODE"] + "/")
import json, time, numpy as np; sys.path.append(os.path.dirname(os.path.abspath(__file__))); import periodic_diag as D; s, sec = int(sys.argv[1]), float(sys.argv[2]); X, y = D.data(s); assert 850_000 <= s < 850_360; T0 = time.time(); C, W, B = [], [], []
def wrap(o, n, f):
    g = getattr(o, n); setattr(o, n, lambda *a, **k: f(g, *a, **k))
def climb(g, P, st, **k): t = time.time(); r = g(P, st, **k); C.append((round(t - T0, 1), round(time.time() - t, 1), len(st.trees), sum(len(th) for _, th in st.items()), round(float(st.lp), 1), round(float(r.lp), 1))); return r
def pursue(g, P): t = time.time(); r = g(P); W.append((round(time.time() - t, 1), round(float(r.lp), 1))); return r
def peel(g, m, st, **k): B.append(round(float(st.lp), 1)); return g(m, st, **k)
wrap(I.Peel, "climb", climb); wrap(I.Peel, "pursue", pursue); wrap(I, "peel", peel); r = U.fit1(X, y, "normal", budget=sec, seed=s, max_gb=8)
print(json.dumps(dict(seed=s, N=X.shape[0], p=X.shape[1], secs=round(r["secs"], 1), limit=sec, scan=W[0], chains=B[0], displaced=bool(W[0][1] > B[0]), climbs=C[:4], periodic=bool(D.per(s)))))
