"""Option linear_only off = the version without the patch: every scored state (key, evidence, prior, constants), the chains and the answer, bit by bit.  usage: python check_off.py DIR_WITHOUT DIR_WITH   (no deadline; 10 data sets, 4 at a time)"""
import os, sys, json, subprocess
from multiprocessing.pool import ThreadPool
ONE = """
import os, sys, hashlib, pickle
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, "."); import numpy as np, bench_synth as S, infer as I
k = int(sys.argv[1]); rng = np.random.default_rng([k, 77]); p, N = (1, 2, 3, 5, 8, 20, 60, 2, 3, 2)[k], (80, 100, 60, 60, 50, 60, 50, 80, 60, 60)[k]; X = rng.uniform(.5, 3, (N, p)); f = 2 + X[:, 0] + (X[:, -1] ** 2 if k % 2 else 0); nz = ("normal", "lognormal", "poisson")[k % 3]
y = rng.poisson(5 * f).astype(float) if nz == "poisson" else f * np.exp(.05 * rng.standard_normal(N)) if nz == "lognormal" else f + .1 * rng.standard_normal(N)
m, tr = I.fast(X, y, nz, seed=k); h = hashlib.sha256(); [h.update(repr((q, x.lev, x.lpr, None if x.v is None else np.asarray(x.v).tobytes())).encode()) for q, x in sorted(m.cache.items(), key=lambda t: repr(t[0]))]; [h.update(repr((s.top, s.trees)).encode()) for t in tr for s in t]
print(nz, N, p, len(m.cache), sum(map(len, tr)), h.hexdigest())
"""
run = lambda a: subprocess.run([sys.executable, "-c", ONE, str(a[1])], cwd=a[0], check=True, capture_output=True, text=True).stdout.strip()
with ThreadPool(4) as P: R = P.map(run, [(d, k) for k in range(10) for d in sys.argv[1:3]], chunksize=1)
for a, b in zip(R[::2], R[1::2]): print(a[:60], "identical" if a == b else "DIFFERENT")
assert R[::2] == R[1::2]
