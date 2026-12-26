"""TabPFN (package 10.5.0, weights v2, defaults, CPU, one thread) on the files of real_block.py: a reference without an equation.  usage: $NL/tab/bin/python real_tab.py run TAG_qq.npz K/N OUT.jsonl      env NL, HOST
Rows like family_drive.py, field keys = the arrays read (_X, _y, _Z of its own fold); predictions for the held-out rows (inputs _Z) in OUT_own.npz, key SEED|tabpfn_own|out.  Its time is not limited to 120 s but by CAP = 30 minutes of the reference host (then status timeout, a failure); late = over 120 s: marked, counted.  beyond_limit: over 500 inputs, every member sees a subset (package default)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
import sys, json, time, signal, tempfile, subprocess, numpy as np, real_block as B; from multiprocessing.pool import ThreadPool
NL, REF, CAP, GB = os.environ["NL"], 20.3, float(os.environ.get("CAP", 1800)), 8; NPROC = 2  # 2 at a time: memory
def one(p, s, out):
    B.watch(sys.modules[__name__], p, s, "XyZ"); import torch, resource; from tabpfn import TabPFNRegressor; from tabpfn.constants import ModelVersion; torch.set_num_threads(1); B.check(p); D = np.load(p); X, y, Xt = (D[f"{s}_{q}"] for q in "XyZ"); t = time.time()
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", ignore_pretraining_limits=True, random_state=0).fit(X, y); v = np.asarray(m.predict(Xt), float); assert v.shape == (len(Xt),) and np.isfinite(v).all(); np.save(out, v)
    print("ROW " + json.dumps(dict(secs_raw=time.time() - t, n=len(y), p=X.shape[1], beyond_limit=X.shape[1] > 500, members=int(m.n_estimators_), peak_gb=round(resource.getrusage(0).ru_maxrss / 2 ** 20, 2))))
def cal(P):
    def f(_): t = time.time(); subprocess.run([NL + "/py/bin/python", "rand_like.py", "fair_term", "109"], cwd=f"{NL}/wt/host", check=True, stdout=subprocess.DEVNULL); return (time.time() - t) / REF
    return float(np.median(P.map(f, range(4), chunksize=1)))
def job(p, s, F, out):
    with tempfile.TemporaryFile("w+") as o, tempfile.TemporaryFile("w+") as e:
        t = time.time(); c = subprocess.run(["timeout", "-s", "KILL", str(CAP * F + 60), sys.executable, os.path.abspath(__file__), "one", p, str(s), out], stdout=o, stderr=e); o.seek(0); e.seek(0); R = [l for l in o if l.startswith("ROW ")]; err = e.read()
    d = time.time() - t; st = "ok" if c.returncode == 0 and R else "timeout" if d > CAP * F else "oom_host" if c.returncode in (-9, 137) else "crash"; r = json.loads(R[0][4:]) if st == "ok" else dict(secs_raw=d, error=err[-600:]); return dict(seed=s, method="tabpfn", arm="tabpfn_own", status=st, secs=round(r["secs_raw"] / F, 1), late=r["secs_raw"] / F > 120) | r
def run(p, shard, out):
    p = os.path.abspath(p); blk = B.check(p)[:16]; k, n = map(int, shard.split("/")); S = sorted(int(q[:-2]) for q in np.load(p).files if q.endswith("_X"))[k::n]; assert S; tag = dict(file=os.path.basename(p), block=blk, driver=B.sha(__file__)[:16], host=os.environ["HOST"], shard=shard); part = out + ".part"; V = lambda s: f"{out}.{s}.npy"
    with ThreadPool(4) as P, ThreadPool(NPROC) as Q:  # no repeat after a drift: nothing here has a budget that depends on the speed; both factors are in the row
        R = [json.loads(l) for l in open(part)] if os.path.exists(part) else []; assert all(r[q] == tag[q] for r in R for q in ("block", "driver")); F = R[0]["host_factor"] if R else cal(P); done = {r["seed"] for r in R}
        for r in Q.imap_unordered(lambda s: job(p, s, F, V(s)), [s for s in S if s not in done]): r |= tag | dict(host_factor=F); R.append(r); open(part, "a").write(json.dumps(r) + "\n"); print(r["seed"], "tabpfn", r["status"], r["secs"], r.get("peak_gb"), flush=True)
        G = cal(P)
    np.savez_compressed(out[:-6] + "_own.npz", **{f"{r['seed']}|tabpfn_own|out": np.load(V(r["seed"])) for r in R if r["status"] == "ok"}); open(out, "w").write("".join(json.dumps(r | dict(host_factor_after=G, own=dict(pred=os.path.basename(out)[:-6] + "_own.npz") if r["status"] == "ok" else None)) + "\n" for r in R)); os.remove(part); [os.remove(V(r["seed"])) for r in R if os.path.exists(V(r["seed"]))]; print("DONE", flush=True)
if __name__ == "__main__": dict(one=one, run=run)[sys.argv[1]](*sys.argv[2:])
