"""Fits of the fresh block for the printed shares (rule: notes/shares_block.md); the function is that of real-data's patches/dense_exp.py, only the seeds differ.  Run inside the checkout of the frozen code: FAMILY_DIR=.. LOG=0|1 python shares_fit.py OUT.jsonl K/N HOST_FACTOR.  LOG = 1: y -> exp((y - mean) / sd).  Resumable; a killed worker stops the run."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, importlib, numpy as np; from concurrent.futures import ProcessPoolExecutor, as_completed
SEEDS = [*range(812_000, 812_200), *range(840_100, 840_200)]
def go(a):
    s, F = a; np.seterr(all="ignore"); sys.path[:0] = [os.getcwd(), os.environ["FAMILY_DIR"]]; import bench_unified as U, model; assert model.SHARE == .5 and "THETA" not in os.environ and model.__file__.startswith(os.getcwd()); D = importlib.import_module("family" if s < 840_000 else "family_dense").draw(s); y = D["y"]; log = os.environ["LOG"] == "1"; m, d = (y.mean(), y.std()) if log else (0., 1.); t = time.time(); _, b = U.fit(D["X"], np.exp((y - m) / d) if log else y, "normal", budget=.92 * 120 * F); st, nats = b["dense"]
    e = lambda q: float(np.mean(((np.log(np.maximum(U.pred(q, D["Xt"]), 1e-300)) * d + m if log else U.pred(q, D["Xt"])) - D["ft"]) ** 2) / D["ft"].var()); return dict(seed=s, log=log, w=model.SHARE, key=str(U.key(b["st"])), k=len(b["st"].trees), logZ=float(b["logZ"]), noise=b["noise"], dense_noise=["normal", "lognormal"][st.top], nats=nats, eq=e(b["st"]), dense=e(st), secs=round(time.time() - t, 1), host_factor=F, host=os.environ["HOST"])
if __name__ == "__main__":
    k, n = map(int, sys.argv[2].split("/")); S = SEEDS[k::n]; done = {json.loads(l)["seed"] for l in open(sys.argv[1])} if os.path.exists(sys.argv[1]) else set(); assert done <= set(S)
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 3))) as P, open(sys.argv[1], "a") as o:
        for q in as_completed([P.submit(go, (s, float(sys.argv[3]))) for s in S if s not in done]): o.write(json.dumps(q.result()) + "\n"); o.flush()
    print("DONE", sys.argv[1], len(S), "rows", flush=True)
