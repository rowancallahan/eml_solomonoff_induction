"""BMS on SRBench (54 problems, noise 0 and .01, seed 0) at 120 reference s: srbench.one (the srbench branch's BMS settings and row format), raw budget 120 x host factor.
usage: BMS_DIR=.. CAL_DIR=.. python srb_bms.py   -> results/srb_bms120ref.jsonl (4 processes, resumable)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
import srbench as S
OUT, REF = "results/srb_bms120ref.jsonl", 120

def cal(P):  # as the grid: median wall of 4 parallel `rand_like.py fair_term 109` / 20.3 s
    def one(_): t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=os.environ["CAL_DIR"], capture_output=True, check=True); return (time.time() - t) / 20.3
    return round(float(np.median(P.map(one, range(4), chunksize=1))), 3)

def go(a):
    name, noise, F = a; B = REF * F; t = time.time()
    r = subprocess.run(["timeout", str(int(B + 2 * S.SIMP + 200)), sys.executable, "srbench.py", "one", "bms", name, "0", str(noise)], capture_output=True, text=True, env=os.environ | dict(BUDGET=str(B)))
    d = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else dict(method="bms", problem=name, seed=0, noise=noise, acc=False, solved=False, secs=round(time.time() - t, 1),
        error="hard timeout" if r.returncode == 124 else "budget exceeded" if "budget exceeded" in r.stderr else r.stderr[-300:])
    return d | dict(budget=REF, secs_raw=d["secs"], secs=round(d["secs"] / F, 1), host_factor=F)

if __name__ == "__main__":
    J = [(n, z) for z in (0., .01) for n in S.SUBSET]; assert len(S.SUBSET) == 54
    done = {(r["problem"], r["noise"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    with ThreadPool(4) as P:
        F = cal(P); print("host factor before", F, flush=True)
        with open(OUT, "a") as f:
            for r in P.imap_unordered(go, [(*j, F) for j in J[:int(os.environ.get("LIMIT", 999))] if j not in done]): f.write(json.dumps(r) + "\n"); f.flush(); print(r["problem"], r["noise"], r.get("error", "ok")[:100], r["secs_raw"], flush=True)
        G = cal(P); print("host factor after", G, flush=True)
    R = [json.loads(l) | dict(host_factor_after=G) for l in open(OUT)]; open(OUT, "w").write("".join(json.dumps(r) + "\n" for r in R)); print("ALL DONE", flush=True)
