"""Family "rational" of branch random-600 (17 draws x PySR, Operon), taken over by this host.
usage: check out random-600 at a278dad, copy this file next to rand600.py, python rand600_rational.py  (4 in parallel, resumable) -> results/random600_{pysr,operon}.jsonl
Fit, strict rule, calibration and row format are rand600.py's own (go / cal / one)."""
import os, json, time
from multiprocessing.pool import ThreadPool
import rand600 as R
OUT = "results/random600_{}.jsonl"
if __name__ == "__main__":
    S = [(r["case"], r["seed"]) for r in map(json.loads, open("results/grid_v2_random.jsonl"))]; D = [d for d in S if R.draw(*d)["meta"]["fam"] == "rational"]; assert len(D) == 17
    done = {(r["method"], r["case"], r["seed"]) for m in R.M if os.path.exists(OUT.format(m)) for r in map(json.loads, open(OUT.format(m)))}
    jobs = [(m, *d) for d in D for m in R.M if (m, *d) not in done]; last = 0; print(len(jobs), "fits to do", flush=True)
    with ThreadPool(4) as P:
        while jobs:
            if time.time() - last > 3600: F, last = R.cal(P), time.time()
            for r in P.imap_unordered(R.go, [(*j, F) for j in jobs[:4]]):
                assert r["front"]; open(OUT.format(r["method"]), "a").write(json.dumps(r) + "\n"); print(time.strftime("%H:%M"), r["method"], r["seed"], r["exact"], r["front_exact"], r["secs"], flush=True)
            jobs = jobs[4:]
    print("done", flush=True)
