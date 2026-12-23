"""TabPFN as a prediction reference on the synthetic family (FAMILY_DIR/family.py of branch grid-audit; open seeds only: the generator refuses the sealed ones). usage: python tabpfn_family.py FIRST N  -> results/tabpfn_family/rows.jsonl and SEED.npz (in, ex: predictions for the 2,000 rows of Xt and Xe); resumable, 4 processes
Package tabpfn, weights v2, defaults, CPU, one thread. Documented limits of v2: 10,000 rows, 500 inputs; above that every ensemble member sees a subset of the inputs (package default), marked beyond_limit. No errors are computed here."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
import sys, json, time, subprocess, numpy as np; from multiprocessing.pool import ThreadPool; O = "results/tabpfn_family"
def one(s):
    sys.path.append(os.environ["FAMILY_DIR"]); import family, torch; from tabpfn import TabPFNRegressor; from tabpfn.constants import ModelVersion; torch.set_num_threads(1); D = {k: v for k, v in family.draw(s).items() if k in ("X", "y", "Xt", "Xe")}; N, p = D["X"].shape; t = time.time()  # no ft, fe, truth
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", ignore_pretraining_limits=True, random_state=0).fit(D["X"], D["y"]); a, b = (np.asarray(m.predict(D[k]), float) for k in ("Xt", "Xe")); assert np.isfinite(a).all() and np.isfinite(b).all()
    np.savez_compressed(f"{O}/{s}.npz", **{"in": a, "ex": b}); print("ROW " + json.dumps(dict(arm="tabpfn_own", seed=s, status="ok", N=N, p=p, version="tabpfn 10.5.0, weights v2", device="cpu, 1 thread", members=int(m.n_estimators_), beyond_limit="inputs > 500: each member sees a subset, package default" if p > 500 else None, secs_raw=round(time.time() - t, 1))))
def small(s): sys.path.append(os.environ["FAMILY_DIR"]); import family; return family.draw(s)["meta"]["p"] < int(os.environ.get("PMAX", 10 ** 9))  # env PMAX: only sets with fewer inputs (time: 20 min for one set at p = 402)
def go(a):
    s, F = a; p = subprocess.run([sys.executable, __file__, "one", str(s)], capture_output=True, text=True); r = json.loads(p.stdout.split("ROW ")[1]) if p.returncode == 0 else None
    return r | dict(secs=round(r["secs_raw"] / F, 1), host_factor=round(F, 3), late=r["secs_raw"] / F > 120, own=dict(pred="tabpfn_dev.npz")) if r else dict(arm="tabpfn_own", seed=s, status=f"exit {p.returncode}: {p.stderr[-300:]}", own=None)
if __name__ == "__main__":
    if sys.argv[1] == "one": one(int(sys.argv[2])); sys.exit()
    os.makedirs(O, exist_ok=True); f = f"{O}/rows.jsonl"; done = {r["seed"] for r in map(json.loads, open(f)) if r["status"] == "ok"} if os.path.exists(f) else set(); a, n = map(int, sys.argv[1:3])
    with ThreadPool(4) as P, open(f, "a") as o:
        import real_cv; F = real_cv.cal(P); print("host factor", round(F, 3), flush=True)
        for r in P.imap_unordered(go, [(s, F) for s in range(a, a + n) if s not in done and small(s)]): o.write(json.dumps(r) + "\n"); o.flush(); print(r, flush=True)
        print("host factor after", round(real_cv.cal(P), 3), flush=True)
    R = {r["seed"]: r for r in map(json.loads, open(f))}; Z = {f"{s}|tabpfn_own|{k}": np.load(f"{O}/{s}.npz")[k] for s, r in R.items() if r["status"] == "ok" for k in ("in", "ex")}; np.savez_compressed("results/tabpfn_dev.npz", **Z); open("results/tabpfn_dev.jsonl", "w").write("".join(json.dumps(R[s]) + "\n" for s in sorted(R)))  # for family_grade.py of the auditor
