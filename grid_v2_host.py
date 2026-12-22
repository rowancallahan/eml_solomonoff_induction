"""grid_v2.py SUITE plus host calibration; runs grid_v2.go unchanged (same cap, 4 in parallel, resumable). usage: python grid_v2_host.py SUITE
Every hour and at each start: drain the pool, time `rand_like.py fair_term 109` 4 in parallel (reference 20.3 s), host_factor = median / 20.3.
Rows: secs_raw (measured), host_factor, secs = secs_raw / host_factor.  The 300 s cap is raw wall time."""
import sys, os, json, time, subprocess, numpy as np, grid_v2 as V
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
def cal1(_):
    t = time.time(); p = subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], capture_output=True, text=True); s = time.time() - t
    r = json.loads(p.stdout); assert p.returncode == 0 and r["key"] == "exp: sq(ln(x1)) + x1" and r["lp"] == 502.19, p.stderr[-500:]; return s
s = sys.argv[1]; path = f"results/grid_v2_{s}.jsonl"; done = {(r["case"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
todo = [(s, *j) for j in V.jobs(s) if j not in done]
with ThreadPoolExecutor(4) as P, open(path, "a") as f:
    while todo:
        ts = list(P.map(cal1, range(4))); h = round(float(np.median(ts)) / 20.3, 3); t0 = time.time(); run = set()
        open(f"results/grid_v2_{s}_host.jsonl", "a").write(json.dumps(dict(time=time.strftime("%F %T"), secs=[round(x, 2) for x in ts], host_factor=h)) + "\n"); print("host_factor", h, flush=True)
        while run or (todo and time.time() - t0 < 3600):
            while todo and len(run) < 4 and time.time() - t0 < 3600: run.add(P.submit(V.go, todo.pop(0)))
            fin, run = wait(run, return_when=FIRST_COMPLETED)
            for r in (x.result() for x in fin):
                f.write(json.dumps(r | dict(secs_raw=r["secs"], host_factor=h, secs=round(r["secs"] / h, 1))) + "\n"); f.flush()
