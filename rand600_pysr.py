"""PySR share of branch random-600 taken over by this host: all periodic and law draws of rand600.py plus its lin_odd rows without a front.
usage: check out random-600 at a278dad, copy this file next to rand600.py, python rand600_pysr.py  (4 in parallel, resumable) -> results/random600_pysr.jsonl
Fit, strict rule, calibration and row format are rand600.py's own (go / cal / one)."""
import os, json, time
from multiprocessing.pool import ThreadPool
import rand600 as R
OUT = "results/random600_pysr.jsonl"
if __name__ == "__main__":
    S = [(r["case"], r["seed"]) for r in map(json.loads, open("results/grid_v2_random.jsonl"))]; fam = {d: R.draw(*d)["meta"]["fam"] for d in S}
    old = [(r["case"], r["seed"]) for r in map(json.loads, open("results/grid_pysr_random600.jsonl")) if "front" not in r]; assert len(old) == 19
    jobs = [d for f in ("periodic", "law") for d in S if fam[d] == f and d not in old] + sorted(old, key=lambda d: fam[d] != "law"); assert len(jobs) == len(set(jobs)) == 51
    done = {(r["case"], r["seed"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set(); jobs = [("pysr", *d) for d in jobs if d not in done]; last = 0; print(len(jobs), "fits to do", flush=True)
    with ThreadPool(4) as P:
        while jobs:
            if time.time() - last > 3600: F, last = R.cal(P), time.time()
            for r in P.imap_unordered(R.go, [(*j, F) for j in jobs[:4]]):
                assert r["front"]; open(OUT, "a").write(json.dumps(r) + "\n"); print(time.strftime("%H:%M"), r["fam"], r["seed"], r["exact"], r["front_exact"], r["secs"], flush=True)
            jobs = jobs[4:]
    print("done", flush=True)
