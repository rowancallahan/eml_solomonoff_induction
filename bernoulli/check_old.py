"""The three older noise models with and without the patch, whole fit without a deadline: every score, constant, chain best, log Z, the answer, the line on small effects and the near-tie note, bit by bit, on open family sets.   usage: python check_old.py DIR_WITHOUT DIR_WITH BLOCKDIR"""
import os, sys, subprocess, glob; from multiprocessing.pool import ThreadPool
ONE = """
import os, sys, hashlib
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, "."); import numpy as np, bench_unified as U
f, s, nz = sys.argv[1:]; D = np.load(f); X, y = D[s + "_X"], D[s + "_y"]; X, y = X[:300], y[:300]; y = np.round(np.abs(y) / np.abs(y).mean() * 5) if nz == "poisson" else y
h = hashlib.sha256()
for r in U.fit(X, y, nz):
    m = r["m"]; [h.update(repr((q, x.lev, x.lpr, None if x.v is None else np.asarray(x.v).tobytes())).encode()) for q, x in sorted(m.cache.items(), key=lambda t: repr(t[0]))]; h.update(repr((r["noise"], r["logZ"], r["mass"], r["chain_best"], U.key(r["st"]), r["st"].v.tobytes(), r.get("say"), r.get("near"), "dense" in r and (r["dense"][0].v.tobytes(), r["dense"][1]))).encode())
print(s, nz, *X.shape, "chosen noise", r["noise"], len(m.cache), h.hexdigest()[:20])
"""
if __name__ == "__main__":
    F = sorted(glob.glob(sys.argv[3] + "/*.npz")); import numpy as np; S = []
    for i in range(10): f = F[(i * len(F)) // 10]; q = sorted(k[:-2] for k in np.load(f).files if k.endswith("_X")); S.append((f, q[i % len(q)], "poisson" if i % 5 == 4 else "normal"))
    run = lambda a: subprocess.run([sys.executable, "-c", ONE, *a[1]], cwd=a[0], check=True, capture_output=True, text=True).stdout.strip()
    with ThreadPool(4) as P: R = P.map(run, [(d, s) for s in S for d in sys.argv[1:3]], chunksize=1)
    for a, b in zip(R[::2], R[1::2]): print(a, "identical" if a == b else "DIFFERENT")
    assert R[::2] == R[1::2]
