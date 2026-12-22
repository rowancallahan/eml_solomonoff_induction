"""grid_v2.py SUITE plus host calibration; runs grid_v2.go unchanged (same cap, 4 in parallel, resumable). usage: python grid_v2_host.py SUITE
Calibration = `rand_like.py fair_term 109` timed 4 in parallel (reference 20.3 s), factor = median / 20.3, before and after each window of at most 1 h (pool drained).
Rows: secs_raw (measured), host_before, host_after, host_factor = their mean, secs = secs_raw / host_factor.  The 300 s cap is raw wall time.
(results/grid_v2_wide.jsonl was written by the first version, which used the factor before the run only.)"""
import sys, os, json, time, subprocess, numpy as np, grid_v2 as V
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
s = sys.argv[1]; path = f"results/grid_v2_{s}.jsonl"
def cal1(_):
    t = time.time(); p = subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], capture_output=True, text=True); d = time.time() - t
    assert p.returncode == 0, p.stderr[-500:]; r = json.loads(p.stdout); assert r["key"] == "exp: sq(ln(x1)) + x1" and r["lp"] == 502.19, r; return d
def cal(P):
    ts = list(P.map(cal1, range(4))); h = round(float(np.median(ts)) / 20.3, 3); print("host_factor", h, flush=True)
    open(f"results/grid_v2_{s}_host.jsonl", "a").write(json.dumps(dict(time=time.strftime("%F %T"), secs=[round(x, 2) for x in ts], host_factor=h)) + "\n"); return h
rows = lambda: [json.loads(l) for l in open(path)] if os.path.exists(path) else []
assert all("host_after" in r for r in rows()), "unfinalised rows from an interrupted window"
done = {(r["case"], r["seed"]) for r in rows()}; todo = [(s, *j) for j in V.jobs(s) if j not in done]
with ThreadPoolExecutor(4) as P:
    h0 = cal(P) if todo else None
    while todo:
        t0 = time.time(); run = set()
        with open(path, "a") as f:
            while run or (todo and time.time() - t0 < 3600):
                while todo and len(run) < 4 and time.time() - t0 < 3600: run.add(P.submit(V.go, todo.pop(0)))
                fin, run = wait(run, return_when=FIRST_COMPLETED)
                for r in (x.result() for x in fin): f.write(json.dumps(r | dict(secs_raw=r["secs"], host_before=h0)) + "\n"); f.flush()
        h1 = cal(P); R = rows()
        for r in R:
            if "host_after" not in r: h = round((r["host_before"] + h1) / 2, 3); r |= dict(host_after=h1, host_factor=h, secs=round(r["secs_raw"] / h, 1))
        open(path, "w").write("".join(json.dumps(r) + "\n" for r in R)); h0 = h1
assert len(rows()) == len(V.jobs(s)); print("done", s)
