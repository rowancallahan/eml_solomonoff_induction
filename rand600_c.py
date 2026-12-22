"""rand600.py (unchanged, its go / cal / draw) restricted to the rational and sparse_lin draws. usage: python rand600_c.py  (resumable) -> results/grid_{pysr,operon}_random600_c.jsonl"""
import os, json, time, collections
import rand600 as R
from multiprocessing.pool import ThreadPool
OUT = "results/grid_{}_random600_c.jsonl"
S = [(r["case"], r["seed"]) for r in map(json.loads, open("results/grid_v2_random.jsonl"))]; fam = {d: R.draw(*d)["meta"]["fam"] for d in S}
jobs = [(m, *d) for f in ("rational", "sparse_lin") for d in S if fam[d] == f for m in R.M]; assert len(jobs) == len(set(jobs)) == 68
done = {(r["method"], r["case"], r["seed"]) for m in R.M if os.path.exists(OUT.format(m)) for r in map(json.loads, open(OUT.format(m)))}
jobs = [j for j in jobs if j not in done]; last = 0
with ThreadPool(4) as P:
    while jobs:
        if time.time() - last > 3600: F, last = R.cal(P), time.time()
        for r in P.imap_unordered(R.go, [(*j, F) for j in jobs[:4]]):
            with open(OUT.format(r["method"]), "a") as f: f.write(json.dumps(r) + "\n")
            print(time.strftime("%H:%M"), r["method"], r["fam"], r["seed"], r["exact"], r["secs"], flush=True)
        jobs = jobs[4:]
print("ALL DONE")
