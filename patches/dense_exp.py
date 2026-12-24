"""Calibration of the evidence sentence on the log scale; marks: notes/dense_family.md. Run inside a checkout of a331ec8 with search-additive's notes/combined.patch (be9cfad8) and patches/dense3.patch: FAMILY_DIR=.. [LOG=0] python dense_exp.py OUT.jsonl k/n HOST_FACTOR (NPROC, default 3: a fit can take 4.7 GB; a killed worker stops the run at once; resumable). LOG=0: y as drawn, the same code on the normal scale. The 300 sets of the first curve with y replaced by exp((y - mean) / sd), so that ln y follows the same laws with normal noise."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, importlib, numpy as np; from concurrent.futures import ProcessPoolExecutor, as_completed
def go(a):
    s, F = a; np.seterr(all="ignore"); sys.path[:0] = [os.getcwd(), os.environ["FAMILY_DIR"]]; import bench_unified as U; D = importlib.import_module("family" if s < 840_000 else "family_dense").draw(s); y = D["y"]; log = os.environ.get("LOG", "1") == "1"; m, d = (y.mean(), y.std()) if log else (0., 1.); t = time.time(); _, b = U.fit(D["X"], np.exp((y - m) / d) if log else y, "normal", budget=.92 * 120 * F); st, nats = b["dense"]
    e = lambda q: float(np.mean(((np.log(np.maximum(U.pred(q, D["Xt"]), 1e-300)) * d + m if log else U.pred(q, D["Xt"])) - D["ft"]) ** 2) / D["ft"].var()); return dict(seed=s, log=log, theta=os.environ.get("THETA"), key=str(U.key(b["st"])), k=len(b["st"].trees), logZ=float(b["logZ"]), noise=b["noise"], dense_noise=["normal", "lognormal"][st.top], nats=nats, eq=e(b["st"]), dense=e(st), secs=round(time.time() - t, 1), host_factor=F)
if __name__ == "__main__":
    k, n = map(int, sys.argv[2].split("/")); done = {json.loads(l)["seed"] for l in open(sys.argv[1])} if os.path.exists(sys.argv[1]) else set()
    J = [s for s in [*range(810_000, 810_200), *range(840_000, 840_100)][k::n] if s not in done][:int(os.environ.get("TRY", 300))]  # TRY=1: one set, to try a host
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 3))) as P, open(sys.argv[1], "a") as o:
        for q in as_completed([P.submit(go, (s, float(sys.argv[3]))) for s in J]): o.write(json.dumps(q.result()) + "\n"); o.flush()  # result() raises when a worker was killed
    assert len({json.loads(l)["seed"] for l in open(sys.argv[1])}) == len(done) + len(J)
